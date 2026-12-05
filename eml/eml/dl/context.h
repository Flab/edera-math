//
// device selection and context (in-order queue + caching allocator)
//

#ifndef EDERA_MATH_DL_CONTEXT_H
#define EDERA_MATH_DL_CONTEXT_H

#include "eml/geom/rn/dl_allocator.h"

#include <cstdlib>
#include <memory>
#include <string>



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


    inline std::string backend_name(const sycl::device &_d)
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
        std::vector<sycl::device> devices = sycl::device::get_devices();
        const char *wanted = std::getenv("EML_DEVICE");

        const sycl::device *best = nullptr;
        int best_score = -1;
        for (const auto &d : devices) {
            int s = device_score(d);
            if (s < 0)
                continue;
            if (wanted != nullptr && backend_name(d) == wanted)
                return d;
            if (s > best_score) {
                best_score = s;
                best = &d;
            }
        }

        if (best == nullptr)
            throw std::runtime_error{"eml::dl: no SYCL GPU with USM device allocations"};
        return *best;
    }//()




//======================================================================================================================
//----CONTEXT
//======================================================================================================================

    /// a device with its in-order queue and its memory pool: tensors keep it alive
    class context
    {
    public:
        explicit context(const sycl::device &_device)
            :m_queue{_device, rethrow_async_error, sycl::property::queue::in_order{}}
            ,m_allocator{std::make_shared<caching_allocator>(m_queue)}
        {}//()

        static std::shared_ptr<context> create(const sycl::device &_device)
        {
            return std::make_shared<context>(_device);
        }//()


        sycl::queue&       queue()        { return m_queue; }
        sycl::device       device() const { return m_queue.get_device(); }
        caching_allocator& allocator()    { return *m_allocator; }

        bool has_fp64() const { return device().has(sycl::aspect::fp64); }

        std::string name() const
        {
            return backend_name(device()) + ": " + device().get_info<sycl::info::device::name>();
        }//()

        /// waits for all the work; the asynchronous errors become exceptions
        void wait() { m_queue.wait_and_throw(); }

    private:
        /// the default handler of AdaptiveCpp calls std::terminate: here the first error is thrown
        static void rethrow_async_error(sycl::exception_list _list)
        {
            for (const std::exception_ptr &e : _list)
                std::rethrow_exception(e);
        }//()

        sycl::queue                         m_queue;
        std::shared_ptr<caching_allocator>  m_allocator;
    };//----


    /// the context of select_device(), created at the first call
    inline std::shared_ptr<context> default_context()
    {
        static std::shared_ptr<context> ctx = context::create(select_device());
        return ctx;
    }//()



}//eml::dl

#endif //EDERA_MATH_DL_CONTEXT_H
