//
// helpers for the eml tests
//

#ifndef EDERA_MATH_TEST_UTILS_H
#define EDERA_MATH_TEST_UTILS_H

#include <gtest/gtest.h>
#include <eml/eml.h>


// the arguments can contain braces with commas: the macros are variadic
#define EXPECT_VEC2_NEAR(...) EXPECT_TRUE(eml_test::near_vec2(__VA_ARGS__))
#define EXPECT_VEC3_NEAR(...) EXPECT_TRUE(eml_test::near_vec3(__VA_ARGS__))
#define EXPECT_VEC4_NEAR(...) EXPECT_TRUE(eml_test::near_vec4(__VA_ARGS__))
#define EXPECT_QUAT_NEAR(...) EXPECT_TRUE(eml_test::near_quat(__VA_ARGS__))
#define EXPECT_MAT4_NEAR(...) EXPECT_TRUE(eml_test::near_mat4(__VA_ARGS__))


namespace eml_test {

    constexpr float eps = 1e-5f;

    inline ::testing::AssertionResult near_values(const float *a, const float *b, int n, float tolerance)
    {
        for (int i = 0; i < n; ++i) {
            if (!(std::abs(a[i] - b[i]) <= tolerance)) {
                ::testing::AssertionResult r = ::testing::AssertionFailure();
                r << "element " << i << ": " << a[i] << " != " << b[i] << " (tolerance " << tolerance << ")\n  got:      ";
                for (int j = 0; j < n; ++j) r << a[j] << " ";
                r << "\n  expected: ";
                for (int j = 0; j < n; ++j) r << b[j] << " ";
                return r;
            }
        }
        return ::testing::AssertionSuccess();
    }

    inline ::testing::AssertionResult near_vec2(eml::vec2 a, eml::vec2 b, float t) { return near_values(eml::to_ptr(a), eml::to_ptr(b), 2, t); }
    inline ::testing::AssertionResult near_vec3(eml::vec3 a, eml::vec3 b, float t) { return near_values(eml::to_ptr(a), eml::to_ptr(b), 3, t); }
    inline ::testing::AssertionResult near_vec4(eml::vec4 a, eml::vec4 b, float t) { return near_values(eml::to_ptr(a), eml::to_ptr(b), 4, t); }
    inline ::testing::AssertionResult near_quat(const eml::quat &a, const eml::quat &b, float t) { return near_values(eml::to_ptr(a), eml::to_ptr(b), 4, t); }
    inline ::testing::AssertionResult near_mat4(const eml::mat4 &a, const eml::mat4 &b, float t) { return near_values(a.e, b.e, 16, t); }

    inline eml::mat4 identity() { return eml::mat4_identity<float>(); }

}//{}

#endif //EDERA_MATH_TEST_UTILS_H
