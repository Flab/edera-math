//
// common_math.h
//

#include "test_utils.h"


TEST(common_math, constants)
{
    EXPECT_FLOAT_EQ(eml::kns::pi<float>, 3.14159265f);
    EXPECT_FLOAT_EQ(eml::kns::pi_2<float>, 3.14159265f * 0.5f);
    EXPECT_FLOAT_EQ(eml::kns::phi<float>, eml::kns::pi<float>);
    EXPECT_NEAR(eml::kns::golden_ratio<double>, 1.6180339887, 1e-9);
}//()


TEST(common_math, deg_rad)
{
    EXPECT_FLOAT_EQ(eml::deg_to_rad(180.f), eml::kns::pi<float>);
    EXPECT_FLOAT_EQ(eml::rad_to_deg(eml::kns::pi_2<float>), 90.f);
    EXPECT_NEAR(eml::cotan(eml::kns::pi_4<float>), 1.f, eml_test::eps);
}//()


TEST(common_math, isequal_is_relative)
{
    EXPECT_TRUE (eml::isequal(1.f, 1.f));
    EXPECT_TRUE (eml::isequal(0.1f + 0.2f, 0.3f));
    EXPECT_TRUE (eml::isequal(1000.f, 1000.0001f));     // was false: absolute epsilon
    EXPECT_FALSE(eml::isequal(1000.f, 1000.1f));
    EXPECT_FALSE(eml::isequal(0.f, 0.001f));
    EXPECT_TRUE (eml::isequal(3, 3));
    EXPECT_FALSE(eml::isequal(3, 4));
}//()


TEST(common_math, clamp_range)
{
    EXPECT_EQ(eml::clamp(5, 0, 3), 3);
    EXPECT_EQ(eml::clamp(-5, 0, 3), 0);
    EXPECT_EQ(eml::clamp(2, 0, 3), 2);

    EXPECT_EQ(eml::range(0.f, 0.f, 1.f, -1.f, 2.f), -1.f);
    EXPECT_EQ(eml::range(1.f, 0.f, 1.f, -1.f, 2.f),  2.f);
    EXPECT_EQ(eml::range_closed(0.f, 0.f, 1.f, -1.f, 2.f), 0.f);
}//()


TEST(common_math, sign_square_cube)
{
    EXPECT_EQ(eml::sign(-3.f), -1);
    EXPECT_EQ(eml::sign(0.f), 0);
    EXPECT_EQ(eml::sign(2), 1);
    EXPECT_EQ(eml::square(3), 9);
    EXPECT_EQ(eml::cube(3), 27);
}//()


TEST(common_math, quadratic)
{
    float x1 = 0, x2 = 0;

    // (x - 2)(x - 1)
    EXPECT_EQ(eml::quadratic(1.f, -3.f, 2.f, x1, x2), 2u);
    EXPECT_FLOAT_EQ(x1, 2.f);
    EXPECT_FLOAT_EQ(x2, 1.f);

    // (x - 3)^2
    EXPECT_EQ(eml::quadratic(1.f, -6.f, 9.f, x1, x2), 1u);
    EXPECT_FLOAT_EQ(x1, 3.f);
    EXPECT_FLOAT_EQ(x2, 3.f);

    // x^2 + 1
    EXPECT_EQ(eml::quadratic(1.f, 0.f, 1.f, x1, x2), 0u);

    // linear: 2x - 4
    EXPECT_EQ(eml::quadratic(0.f, 2.f, -4.f, x1, x2), 1u);
    EXPECT_FLOAT_EQ(x1, 2.f);

    // double precision
    double d1 = 0, d2 = 0;
    EXPECT_EQ(eml::quadratic(1.0, -3.0, 2.0, d1, d2), 2u);
    EXPECT_DOUBLE_EQ(d1, 2.0);
}//()


TEST(common_math, primes)
{
    EXPECT_FALSE(eml::is_prime(0));     // was true
    EXPECT_FALSE(eml::is_prime(1));     // was true
    EXPECT_TRUE (eml::is_prime(2));
    EXPECT_TRUE (eml::is_prime(13));
    EXPECT_FALSE(eml::is_prime(15));

    EXPECT_EQ(eml::next_prime_num(0), 2);
    EXPECT_EQ(eml::next_prime_num(14), 17);
    EXPECT_EQ(eml::next_prime_num(17), 17);
}//()


TEST(common_math, hash)
{
    EXPECT_EQ(eml::hash_sdbm<uint32_t>(""), 0u);
    EXPECT_EQ(eml::hash_sdbm<uint32_t>("abc"), eml::hash_sdbm<uint32_t>("abc"));
    EXPECT_NE(eml::hash_sdbm<uint32_t>("abc"), eml::hash_sdbm<uint32_t>("abd"));
}//()


TEST(common_math, ndc)
{
    EXPECT_FLOAT_EQ(eml::ndc_x(800.f, 0.f), -1.f);
    EXPECT_FLOAT_EQ(eml::ndc_x(800.f, 800.f), 1.f);
    EXPECT_FLOAT_EQ(eml::ndc_y(600.f, 0.f), 1.f);
    EXPECT_FLOAT_EQ(eml::ndc_y(600.f, 600.f), -1.f);
}//()
