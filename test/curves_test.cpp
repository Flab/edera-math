//
// curves.h and interpolation.h
//

#include "test_utils.h"

using eml_test::eps;


TEST(curves, bezier)
{
    EXPECT_FLOAT_EQ(eml::bezier_quadratic_scalar(0.f, 1.f, 0.f, 0.5f), 0.5f);
    EXPECT_FLOAT_EQ(eml::bezier_quadratic_scalar(2.f, 5.f, 7.f, 0.f), 2.f);
    EXPECT_FLOAT_EQ(eml::bezier_quadratic_scalar(2.f, 5.f, 7.f, 1.f), 7.f);

    eml::vec3 a{0, 0, 0}, b{1, 2, 0}, c{2, 0, 0}, d{3, 2, 0};
    EXPECT_VEC3_NEAR(eml::bezier_quadratic(a, b, c, 0.5f), (eml::vec3{1, 1, 0}), eps);

    // the third coefficient of the cubic was 2 instead of 3
    EXPECT_FLOAT_EQ(eml::bezier_cubic(0.f, 1.f, 2.f, 3.f, 0.5f), 1.5f);
    EXPECT_FLOAT_EQ(eml::bezier_cubic(4.f, 4.f, 4.f, 4.f, 0.3f), 4.f);
    EXPECT_VEC3_NEAR(eml::bezier_cubic(a, b, c, d, 0.f), a, eps);
    EXPECT_VEC3_NEAR(eml::bezier_cubic(a, b, c, d, 1.f), d, eps);
    EXPECT_VEC3_NEAR(eml::bezier_cubic(a, b, c, d, 0.5f), (eml::vec3{1.5f, 1, 0}), eps);
}//()


TEST(curves, hermite)
{
    EXPECT_FLOAT_EQ(eml::hermite_cubic_scalar(1.f, 0.f, 3.f, 0.f, 0.f), 1.f);
    EXPECT_FLOAT_EQ(eml::hermite_cubic_scalar(1.f, 0.f, 3.f, 0.f, 1.f), 3.f);
    EXPECT_FLOAT_EQ(eml::hermite_cubic_scalar(1.f, 0.f, 3.f, 0.f, 0.5f), 2.f);

    eml::vec3 p0{0, 0, 0}, p1{2, 0, 0}, m{2, 0, 0};
    // with tangents equal to p1 - p0 it is a straight line
    EXPECT_VEC3_NEAR(eml::hermite_cubic(p0, m, p1, m, 0.25f), (eml::vec3{0.5f, 0, 0}), eps);

    eml::quat q0{1, 0, 0, 0}, q1{0, 1, 0, 0}, zero{0, 0, 0, 0};
    EXPECT_QUAT_NEAR(eml::hermite_cubic(q0, zero, q1, zero, 0.f), q0, eps);
    EXPECT_QUAT_NEAR(eml::hermite_cubic(q0, zero, q1, zero, 1.f), q1, eps);
}//()


TEST(curves, catmull_rom)
{
    // the formula was wrong: the curve goes through b and c
    eml::vec3 a{0, 0, 0}, b{1, 1, 0}, c{2, 0, 0}, d{3, 1, 0};
    EXPECT_VEC3_NEAR(eml::catmull_rom(a, b, c, d, 0.f), b, eps);
    EXPECT_VEC3_NEAR(eml::catmull_rom(a, b, c, d, 1.f), c, eps);

    // equally spaced points on a line: linear
    eml::vec3 l0{0, 0, 0}, l1{1, 0, 0}, l2{2, 0, 0}, l3{3, 0, 0};
    EXPECT_VEC3_NEAR(eml::catmull_rom(l0, l1, l2, l3, 0.5f), (eml::vec3{1.5f, 0, 0}), eps);
}//()


TEST(interpolation, smoothstep)
{
    // it used (t - b) instead of (t - a)
    EXPECT_FLOAT_EQ(eml::smoothstep(0.f, 1.f, -1.f), 0.f);
    EXPECT_FLOAT_EQ(eml::smoothstep(0.f, 1.f,  2.f), 1.f);
    EXPECT_FLOAT_EQ(eml::smoothstep(0.f, 1.f, 0.5f), 0.5f);
    EXPECT_FLOAT_EQ(eml::smoothstep(2.f, 4.f, 3.f), 0.5f);
    EXPECT_FLOAT_EQ(eml::smoothstep(0.f, 1.f, 0.25f), 0.15625f);

    // the constant was 1 instead of 10
    EXPECT_FLOAT_EQ(eml::smoothstep_perlin(0.f, 1.f, 0.f), 0.f);
    EXPECT_FLOAT_EQ(eml::smoothstep_perlin(0.f, 1.f, 1.f), 1.f);
    EXPECT_FLOAT_EQ(eml::smoothstep_perlin(0.f, 1.f, 0.5f), 0.5f);

    // vector versions returned tmp * 3 - tmp * 2
    eml::vec2 r2 = eml::smoothstep(eml::vec2{0, 0}, eml::vec2{1, 4}, 0.25f);
    EXPECT_NEAR(r2.x, 0.15625f, eps);
    EXPECT_NEAR(r2.y, eml::smoothstep(0.f, 4.f, 0.25f), eps);

    eml::vec3 r3 = eml::smoothstep(eml::vec3{0, 0, 0}, eml::vec3{1, 1, 1}, 0.5f);
    EXPECT_VEC3_NEAR(r3, (eml::vec3{0.5f, 0.5f, 0.5f}), eps);
}//()
