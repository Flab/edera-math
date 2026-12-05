//
// Created by Fabio Gagliardi on 12/2/2026.
//
// device selection and context (in-order queue + caching allocator)
//

#ifndef EDERA_MATH_DL_CONTEXT_H
#define EDERA_MATH_DL_CONTEXT_H

#include "eml/dl/allocator.h"

#include <cstdlib>
#include <cstring>



namespace eml::dl{



//======================================================================================================================
//----DEVICE SELECTION
//======================================================================================================================

    /// sycl::gpu_selector_v can choose an integrated GPU (OpenCL) instead of the CUDA one:
    /// CUDA and HIP come first, then the other GPUs, then the CPU
    /// only GPUs: the OpenMP CPU device that AdaptiveCpp adds by itself is not used
    inline int device_score(const sycl::device &_d)
    {
        if (!_d.has(sycl::aspect::usm_device_allocations) || !_d.is_gpu())
            return -1;

        int score = 0;
        if (_d.is_gpu())
            score += 100;
        if (_d.get_backend() == sycl::backend::cuda || _d.get_backend() == sycl::backend::hip)
            score += 50;
        return score;
    }//()


    inline const char* backend_name(const sycl::device &_d)
    {
        switch (_d.get_backend()) {
            case sycl::backend::cuda:       return "cuda";
            case sycl::backend::hip:        return "hip";
            case sycl::backend::ocl:        return "ocl";
            case sycl::backend::omp:        return "omp";
            case sycl::backend::level_zero: return "level_zero";
            default:                        return "other";
        }
    }//()


    /// the best GPU, or the first GPU of the backend in the variable EML_DEVICE (cuda, hip, ocl, level_zero)
    inline sycl::device select_device()
    {
        // the list comes from SYCL as a std::vector: it is only read here
        const auto devices = sycl::device::get_devices();
        const char *wanted = std::getenv("EML_DEVICE");

        const sycl::device *best = nullptr;
        int best_score = -1;
        for (const auto &d : devices) {
            int s = device_score(d);
            if (s < 0)
                continue;
            if (wanted != nullptr && std::strcmp(backend_name(d), wanted) == 0)
                return d;
            if (s > best_score) {
                best_score = s;
                best = &d;
            }
        }

        EML_DL_CHECK(best != nullptr, "no SYCL GPU with USM device allocations");
        return *best;
    }//()




//======================================================================================================================
//----CONTEXT
//======================================================================================================================

    class context;
    using context_ptr = ref_ptr<context>;


    /// a device with its in-order queue and its memory pool: tensors keep it alive (ref_ptr)
    class context : public ref_counted
    {
    public:
        explicit context(const sycl::device &_device)
            :m_queue{_device, abort_on_async_error, sycl::property::queue::in_order{}}
            ,m_allocator{m_queue}
            ,m_max_group{_device.get_info<sycl::info::device::max_work_group_size>()}
            ,m_units{size_t(_device.get_info<sycl::info::device::max_compute_units>())}
        {}//()

        context(const context&) = delete;
        context& operator =(const context&) = delete;

        static context_ptr create(const sycl::device &_device)
        {
            return make_ref<context>(_device);
        }//()


        sycl::queue&       queue()        { return m_queue; }
        sycl::device       device() const { return m_queue.get_device(); }
        caching_allocator& allocator()    { return m_allocator; }

        bool has_fp64() const { return device().has(sycl::aspect::fp64); }

        /// the most work items in a group (read once: asking the device every time costs)
        size_t max_group_size() const { return m_max_group; }

        /// the compute units (streaming multiprocessors, execution unit groups): fewer groups leave some idle
        size_t compute_units() const { return m_units; }

        /// "cuda: NVIDIA GeForce RTX 2070 Super"
        string_t name() const
        {
            // get_info gives a std::string (SYCL API): it is copied at once
            string_t n{backend_name(device())};
            n.append_frw(": ");
            n.append_frw(device().get_info<sycl::info::device::name>().c_str());
            return n;
        }//()

        /// waits for all the work; an asynchronous error aborts
        void wait() { m_queue.wait_and_throw(); }

    private:
        /// SYCL reports the errors of the kernels as exceptions in a list: eml prints the first one and aborts
        static void abort_on_async_error(sycl::exception_list _list)
        {
            for (const std::exception_ptr &e : _list) {
                try {
                    std::rethrow_exception(e);
                } catch (const sycl::exception &ex) {
                    EML_DL_FAIL("asynchronous SYCL error: %s", ex.what());
                } catch (...) {
                    EML_DL_FAIL("asynchronous SYCL error");
                }
            }
        }//()

        sycl::queue        m_queue;
        caching_allocator  m_allocator;
        size_t             m_max_group;
        size_t             m_units;
    };//----


    /// the context of select_device(), created at the first call
    inline const context_ptr& default_context()
    {
        static context_ptr ctx = context::create(select_device());
        return ctx;
    }//()



}//eml::dl

#endif //EDERA_MATH_DL_CONTEXT_H
