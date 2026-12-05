//
// Created by Fabio Gagliardi on 12/2/2026.
//
// caching allocator for device memory (SYCL USM, AdaptiveCpp)
//
// why it exists (measured with AdaptiveCpp 25.10):
//  - sycl::free waits until the device is idle (CUDA and OpenCL): freeing a temporary
//    after each operation serializes the whole pipeline
//  - malloc_device + free costs ~10 us on CUDA and OpenCL
//  - sycl::usm_allocator does not support usm::alloc::device (static_assert)
//  - a failed allocation returns nullptr AND leaves a global asynchronous error in the runtime:
//    if nobody takes it, the next wait_and_throw (or the end of the program) calls std::terminate
//
// the allocator keeps the freed blocks and gives them back to the next allocations: one list of
// free blocks for every size class (round_size), in an array indexed by the class, no hash table.
// the caller gives back the size with the pointer (the tensors know it): no table of the blocks in use.
//
// it is safe because every block belongs to ONE in-order queue: an operation that
// reuses a block is executed after all the operations that used it before.
// a pointer must not be used on another queue without waiting first.
//

#ifndef EDERA_MATH_DL_ALLOCATOR_H
#define EDERA_MATH_DL_ALLOCATOR_H

#include <sycl/sycl.hpp>
#include "eml/config.h"
#include "eml/dl/core.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>



namespace eml::dl{



//======================================================================================================================
//----PROGRAM EXIT
//======================================================================================================================
// the CUDA runtime registers its cleanup at exit with the first cudaMalloc: a context in a static
// variable is destroyed after it, and a sycl::free in that moment crashes (segmentation fault).
// after its first allocation every allocator registers this callback: it runs before the cleanup of
// the backends used until then, and from that moment the allocators do not call the device any more
// (the system takes back the memory at the end of the process)

    namespace detail{

        inline std::atomic<bool>& program_exiting()
        {
            static std::atomic<bool> flag{false};
            return flag;
        }//()

        inline void set_program_exiting()
        {
            program_exiting().store(true);
        }//()

    }//detail




//======================================================================================================================
//----STATISTICS
//======================================================================================================================

    struct allocator_stats
    {
        size_t bytes_in_use       = 0;  ///< bytes given to tensors
        size_t bytes_cached       = 0;  ///< bytes freed by the tensors, kept for reuse
        size_t device_allocations = 0;  ///< real calls to sycl::malloc_device
        size_t cache_hits         = 0;  ///< allocations served by the cache
    };//----




//======================================================================================================================
//----CACHING ALLOCATOR
//======================================================================================================================

    class caching_allocator
    {
    public:
        static constexpr size_t alignment = 256;   ///< the same on every backend (OpenMP gives 64 by default)

        static constexpr size_t small_step   = 512;
        static constexpr size_t large_start  = size_t(1) << 20;
        static constexpr size_t small_classes = large_start / small_step;          ///< 2048
        static constexpr size_t size_classes  = small_classes + 4 * (63 - 20);     ///< up to 2^63 bytes


        explicit caching_allocator(sycl::queue _queue)
            :m_queue{std::move(_queue)}
            ,m_errors{m_queue.get_context(), m_queue.get_device(), drain_allocation_errors}
        {
            EML_ASSERT(m_queue.is_in_order(), "caching_allocator: the queue must be in order");
            m_free.reserve(size_classes);
            for (size_t i = 0; i < size_classes; ++i)
                m_free.insert();                // empty lists: no memory until a block is freed
        }//()

        caching_allocator(const caching_allocator&) = delete;
        caching_allocator& operator =(const caching_allocator&) = delete;

        ~caching_allocator()
        {
            if (!detail::program_exiting().load())
                empty_cache();
        }//()


        /// size of the block really reserved for _bytes
        /// up to 1 MiB: multiple of 512 bytes, then 4 steps for each power of 2 (waste < 25%)
        static constexpr size_t round_size(size_t _bytes)
        {
            if (_bytes == 0)
                return small_step;
            if (_bytes <= large_start)
                return (_bytes + small_step - 1) / small_step * small_step;

            size_t p = large_start;
            while (p * 2 < _bytes)
                p *= 2;
            size_t step = p / 4;
            return (_bytes + step - 1) / step * step;
        }//()

        /// index of the list of free blocks of a rounded size
        static constexpr size_t size_class(size_t _rounded)
        {
            if (_rounded <= large_start)
                return _rounded / small_step - 1;
            size_t p = large_start;
            while (p * 2 < _rounded)
                p *= 2;
            size_t k = _rounded / (p / 4);                                 // 5 .. 8
            return small_classes + 4 * size_t(__builtin_ctzll(p) - 20) + (k - 5);
        }//()


        /// a block of at least _bytes; nullptr if the device has no memory, also after releasing the cache
        void* try_allocate(size_t _bytes)
        {
            const size_t size = round_size(_bytes);
            std::lock_guard<std::mutex> lock{m_mutex};

            array_t<void*> &list = m_free[size_class(size)];
            if (!list.empty()) {
                void *p = list[list.size() - 1];
                list.pop();
                m_stats.bytes_cached -= size;
                m_stats.bytes_in_use += size;
                ++m_stats.cache_hits;
                return p;
            }

            void *p = device_alloc(size);
            if (p == nullptr) {
                // out of memory: give the cached blocks back to the device and try again
                release_cached_locked();
                p = device_alloc(size);
            }
            if (p == nullptr)
                return nullptr;

            ++m_stats.device_allocations;
            m_stats.bytes_in_use += size;
            return p;
        }//()

        /// a block of at least _bytes; aborts if the device has no memory
        void* allocate(size_t _bytes)
        {
            void *p = try_allocate(_bytes);
            EML_DL_CHECK(p != nullptr, "caching_allocator: out of device memory (%zu bytes)", _bytes);
            return p;
        }//()


        /// the block goes back to the cache: no wait, no sycl::free. _bytes is the size asked to allocate
        void deallocate(void *_ptr, size_t _bytes)
        {
            if (_ptr == nullptr)
                return;

            const size_t size = round_size(_bytes);
            std::lock_guard<std::mutex> lock{m_mutex};
            EML_DL_CHECK(m_stats.bytes_in_use >= size, "caching_allocator: block of %zu bytes not allocated here", size);
            m_free[size_class(size)].push_expand(_ptr);
            m_stats.bytes_in_use -= size;
            m_stats.bytes_cached += size;
        }//()


        /// frees the cached blocks (waits for the queue)
        void empty_cache()
        {
            std::lock_guard<std::mutex> lock{m_mutex};
            release_cached_locked();
        }//()


        allocator_stats stats() const
        {
            std::lock_guard<std::mutex> lock{m_mutex};
            return m_stats;
        }//()


        sycl::queue& queue() { return m_queue; }


    private:
        /// the allocation errors are removed (try_allocate reports them with nullptr),
        /// any other asynchronous error aborts. SYCL gives its errors as exceptions: they are taken here
        static void drain_allocation_errors(sycl::exception_list _list)
        {
            for (const std::exception_ptr &e : _list) {
                try {
                    std::rethrow_exception(e);
                } catch (const sycl::exception &ex) {
                    if (ex.code() != sycl::errc::memory_allocation)
                        EML_DL_FAIL("caching_allocator: SYCL error: %s", ex.what());
                }
            }
        }//()

        void* device_alloc(size_t _size)
        {
            void *p = nullptr;
            try {
                p = sycl::aligned_alloc_device(alignment, _size, m_queue);
            } catch (const sycl::exception &ex) {
                if (ex.code() != sycl::errc::memory_allocation)
                    EML_DL_FAIL("caching_allocator: SYCL error: %s", ex.what());
            }
            if (p == nullptr) {
                m_errors.throw_asynchronous();   // takes the global error of the failed allocation
                return nullptr;
            }

            if (!m_exit_registered) {
                // after the first allocation: the backend has already registered its cleanup
                std::atexit(detail::set_program_exiting);
                m_exit_registered = true;
            }
            return p;
        }//()

        void release_cached_locked()
        {
            if (m_stats.bytes_cached == 0)
                return;

            m_queue.wait();
            for (array_t<void*> &list : m_free) {
                for (void *p : list)
                    sycl::free(p, m_queue);
                list.clear();
            }
            m_stats.bytes_cached = 0;
        }//()


        sycl::queue                     m_queue;
        sycl::queue                     m_errors;   ///< only to take the errors of the allocations
        mutable std::mutex              m_mutex;
        array_t<array_t<void*>>         m_free;     ///< size class -> freed blocks
        allocator_stats                 m_stats;
        bool                            m_exit_registered = false;
    };//----



}//eml::dl

#endif //EDERA_MATH_DL_ALLOCATOR_H
