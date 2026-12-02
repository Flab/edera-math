//
// rn_types.h, n_vec.h, common_stat.h, eml_log.h
//

#include "test_utils.h"
#include <eml/eml_log.h>


TEST(rn_vec, construct)
{
    eml::vecn_t<float, 5> z;
    for (size_t i = 0; i < 5; ++i)
        EXPECT_EQ(z[i], 0.f);

    // the values were ignored
    float values[] = {1, 2, 3};
    eml::vecn_t<float, 5> v{values, 3};
    EXPECT_EQ(v[0], 1.f);
    EXPECT_EQ(v[2], 3.f);
    EXPECT_EQ(v[4], 0.f);

    eml::vecn_t<float, 3> a{{1.f, 2.f, 3.f}};
    eml::vecn_t<float, 3> b = a;
    EXPECT_EQ(b[1], 2.f);
    EXPECT_EQ((eml::vecn_t<float, 3>::size()), 3u);
    EXPECT_EQ((*a)[2], 3.f);
}//()


TEST(rn_vec, ops)
{
    eml::vecn_t<float, 4> a{{1.f, 2.f, 2.f, 4.f}};
    eml::vecn_t<float, 4> b{{1.f, 0.f, 0.f, 0.f}};

    // isequal stopped at the first equal component
    EXPECT_TRUE (eml::isequal(a, a));
    EXPECT_FALSE(eml::isequal(a, b));
    EXPECT_FALSE(eml::isequal(b, a));

    EXPECT_FLOAT_EQ(eml::dot(a, b), 1.f);
    EXPECT_FLOAT_EQ(eml::length_sq(a), 25.f);
    EXPECT_FLOAT_EQ(eml::length(a), 5.f);

    // distance had no square root
    EXPECT_FLOAT_EQ(eml::distance_sq(a, b), 24.f);
    EXPECT_FLOAT_EQ(eml::distance(a, b), std::sqrt(24.f));

    // normalize divided by the square length
    eml::vecn_t<float, 4> n = eml::normalized(a);
    EXPECT_NEAR(eml::length(n), 1.f, 1e-6f);
    EXPECT_FLOAT_EQ(n[3], 0.8f);

    eml::normalize(a);
    EXPECT_NEAR(eml::length(a), 1.f, 1e-6f);
}//()


TEST(rn_mat, column_major)
{
    // 2 columns, 3 rows
    eml::matn_t<float, 2, 3> m{{1.f, 2.f, 3.f,   4.f, 5.f, 6.f}};
    EXPECT_EQ(m[0][2], 3.f);
    EXPECT_EQ(m[1][0], 4.f);
    EXPECT_EQ((eml::matn_t<float, 2, 3>::columns()), 2u);
    EXPECT_EQ((eml::matn_t<float, 2, 3>::rows()), 3u);

    eml::matn_t<float, 2, 3> c = m;
    EXPECT_EQ(c[1][2], 6.f);
}//()


TEST(stat, average_variance)
{
    float v[] = {2, 4, 4, 4, 5, 5, 7, 9};
    EXPECT_FLOAT_EQ(eml::average(v, 8), 5.f);
    EXPECT_FLOAT_EQ(eml::variance(v, 8), 4.f);
}//()


TEST(log, prints)
{
    // only checks that they run: the output goes to stdout
    testing::internal::CaptureStdout();
    eml::log(eml::vec3{1, 2, 3});
    eml::log(eml::quat{});
    eml::log(eml::dual_quat{});
    eml::log(eml::mat2{1, 2, 3, 4});
    eml::log(eml::mat3_identity<float>());
    eml::log(eml::translation(1.f, 2.f, 3.f));
    eml::log(eml::vecn_t<float, 12>{});
    eml::log(eml::matn_t<float, 2, 3>{});
    std::string out = testing::internal::GetCapturedStdout();

    // mat4 is printed by rows: the translation is the last column
    EXPECT_NE(out.find("1.0000 0.0000 0.0000 1.0000"), std::string::npos);
    EXPECT_NE(out.find("mat_2_3["), std::string::npos);
}//()
