//
// Created by Fabio Gagliardi on 12/2/2026.
//
// helpers for the deep learning tests: every test runs on every device
// (the tests use the standard library for their own data: the library under test does not)
//

#ifndef EDERA_MATH_DL_TEST_UTILS_H
#define EDERA_MATH_DL_TEST_UTILS_H

#include <gtest/gtest.h>
#include <eml/dl.h>

#include <string>
#include <vector>


//----the host arrays of eml (edera::darray) compared with std::vector in the expectations
namespace edera {

    template<typename T, size_t A> bool operator ==(const darray<T, A> &_a, const std::vector<T> &_b)
    {
        if (_a.size() != _b.size())
            return false;
        for (size_t i = 0; i < _b.size(); ++i)
            if (!(_a[i] == _b[i]))
                return false;
        return true;
    }//()

    template<typename T, size_t A> bool operator ==(const darray<T, A> &_a, const darray<T, A> &_b)
    {
        return _a == std::vector<T>(_b.begin(), _b.end());
    }//()

    template<typename T, size_t A> bool operator !=(const darray<T, A> &_a, const darray<T, A> &_b) { return !(_a == _b); }

}//{}


namespace eml_dl_test {

    using namespace eml::dl;

    /// one context for each device that supports USM device allocations
    inline const std::vector<context_ptr>& contexts()
    {
        static std::vector<context_ptr> all = []{
            std::vector<context_ptr> v;
            for (const auto &d : sycl::device::get_devices())
                if (device_score(d) >= 0)
                    v.push_back(context::create(d));
            return v;
        }();
        return all;
    }//()

    inline std::vector<size_t> device_indices()
    {
        std::vector<size_t> v;
        for (size_t i = 0; i < contexts().size(); ++i)
            v.push_back(i);
        return v;
    }//()

    /// test name: backend and index (cuda_1)
    inline std::string device_name(const ::testing::TestParamInfo<size_t> &_info)
    {
        return std::string{backend_name(contexts()[_info.param]->device())} + "_" + std::to_string(_info.param);
    }//()

    /// the values of a tensor in a std::vector
    template<typename T> std::vector<T> host(const tensor<T> &_t)
    {
        array_t<T> a = _t.to_host();
        return std::vector<T>(a.begin(), a.end());
    }//()


    class on_device : public ::testing::TestWithParam<size_t>
    {
    protected:
        context_ptr ctx = contexts()[GetParam()];

        tensorf from(const std::vector<float> &_v, const shape_t &_s)
        {
            return tensorf::from_host(_v.data(), _v.size(), _s, ctx);
        }//()

        template<typename T> tensor<T> from_t(const std::vector<T> &_v, const shape_t &_s)
        {
            return tensor<T>::from_host(_v.data(), _v.size(), _s, ctx);
        }//()
    };//[]

}//{}


#define EML_DL_DEVICE_TESTS(fixture) \
    INSTANTIATE_TEST_SUITE_P(devices, fixture, ::testing::ValuesIn(eml_dl_test::device_indices()), eml_dl_test::device_name)


#define EXPECT_VALUES_NEAR(tensor_, expected_, tolerance_)                                    \
    do {                                                                                     \
        std::vector<float> got_ = eml_dl_test::host(tensor_);                                \
        std::vector<float> exp_ = (expected_);                                               \
        ASSERT_EQ(got_.size(), exp_.size());                                                 \
        for (size_t i_ = 0; i_ < got_.size(); ++i_)                                          \
            EXPECT_NEAR(got_[i_], exp_[i_], (tolerance_)) << "element " << i_;               \
    } while (0)


/// eml aborts on a wrong argument (like edera): the statement must die with the eml error message.
/// threadsafe: the child process runs the binary again, a fork would share the GPU runtime of the parent
#define EXPECT_EML_DEATH(statement_)                                                          \
    do {                                                                                     \
        GTEST_FLAG_SET(death_test_style, "threadsafe");                                      \
        EXPECT_DEATH(statement_, "EML ERROR");                                               \
    } while (0)


#endif //EDERA_MATH_DL_TEST_UTILS_H
