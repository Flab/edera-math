//
// helpers for the deep learning tests: every test runs on every device
//

#ifndef EDERA_MATH_DL_TEST_UTILS_H
#define EDERA_MATH_DL_TEST_UTILS_H

#include <gtest/gtest.h>
#include <eml/dl.h>

#include <map>
#include <string>
#include <vector>


namespace eml_dl_test {

    using namespace eml::dl;

    /// one context for each device that supports USM device allocations
    inline const std::vector<std::shared_ptr<context>>& contexts()
    {
        static std::vector<std::shared_ptr<context>> all = []{
            std::vector<std::shared_ptr<context>> v;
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
        return backend_name(contexts()[_info.param]->device()) + "_" + std::to_string(_info.param);
    }//()


    class on_device : public ::testing::TestWithParam<size_t>
    {
    protected:
        std::shared_ptr<context> ctx = contexts()[GetParam()];

        tensorf from(const std::vector<float> &_v, const shape_t &_s) { return tensorf::from_host(_v, _s, ctx); }
    };

}//{}


#define EML_DL_DEVICE_TESTS(fixture) \
    INSTANTIATE_TEST_SUITE_P(devices, fixture, ::testing::ValuesIn(eml_dl_test::device_indices()), eml_dl_test::device_name)


#define EXPECT_VALUES_NEAR(tensor_, expected_, tolerance_)                                    \
    do {                                                                                     \
        std::vector<float> got_ = (tensor_).to_host();                                       \
        std::vector<float> exp_ = (expected_);                                               \
        ASSERT_EQ(got_.size(), exp_.size());                                                 \
        for (size_t i_ = 0; i_ < got_.size(); ++i_)                                          \
            EXPECT_NEAR(got_[i_], exp_[i_], (tolerance_)) << "element " << i_;               \
    } while (0)


#endif //EDERA_MATH_DL_TEST_UTILS_H
