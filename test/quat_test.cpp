//
// quat.h
//

#include "test_utils.h"

using eml_test::eps;


TEST(r4_quat, default_is_identity)
{
    eml::quat q;
    EXPECT_QUAT_NEAR(q, (eml::quat{1, 0, 0, 0}), 0.f);
}//()


TEST(r4_quat, add_sub)
{
    // operator + and - called themselves (infinite recursion)
    eml::quat a{1, 2, 3, 4};
    eml::quat b{5, 6, 7, 8};
    EXPECT_QUAT_NEAR(a + b, (eml::quat{6, 8, 10, 12}), eps);
    EXPECT_QUAT_NEAR(a - b, (eml::quat{-4, -4, -4, -4}), eps);
    EXPECT_QUAT_NEAR(-a, (eml::quat{-1, -2, -3, -4}), eps);

    eml::quat c = a;
    c += b;
    EXPECT_QUAT_NEAR(c, (eml::quat{6, 8, 10, 12}), eps);
    c -= b;
    EXPECT_QUAT_NEAR(c, a, eps);

    EXPECT_NEAR(eml::distance(a, b), 8.f, eps);
    EXPECT_NEAR(eml::distance_sq(a, b), 64.f, eps);
}//()


TEST(r4_quat, hamilton_product)
{
    // the product was wrong
    eml::quat a{1, 2, 3, 4};
    eml::quat b{5, 6, 7, 8};
    EXPECT_QUAT_NEAR(a * b, (eml::quat{-60, 12, 30, 24}), eps);
    EXPECT_QUAT_NEAR(b * a, (eml::quat{-60, 20, 14, 32}), eps);

    eml::quat c = a;
    c *= b;
    EXPECT_QUAT_NEAR(c, (eml::quat{-60, 12, 30, 24}), eps);

    // i * j = k
    EXPECT_QUAT_NEAR((eml::quat{0, 1, 0, 0}) * (eml::quat{0, 0, 1, 0}), (eml::quat{0, 0, 0, 1}), eps);
}//()


TEST(r4_quat, scalar_ops)
{
    eml::quat a{1, 2, 3, 4};
    EXPECT_QUAT_NEAR(a * 2.f, (eml::quat{2, 4, 6, 8}), eps);
    EXPECT_QUAT_NEAR(2.f * a, (eml::quat{2, 4, 6, 8}), eps);
    EXPECT_QUAT_NEAR(a / 2.f, (eml::quat{0.5f, 1, 1.5f, 2}), eps);
}//()


TEST(r4_quat, length_normalize)
{
    eml::quat a{1, 2, 3, 4};
    EXPECT_FLOAT_EQ(eml::length_sq(a), 30.f);
    EXPECT_FLOAT_EQ(eml::length(a), std::sqrt(30.f));
    EXPECT_NEAR(eml::length(eml::normalize(a)), 1.f, eps);
    EXPECT_FLOAT_EQ(eml::dot(a, a), 30.f);
}//()


TEST(r4_quat, conjugate_inverse_division)
{
    eml::quat a{1, 2, 3, 4};
    EXPECT_QUAT_NEAR(eml::conjugate(a), (eml::quat{1, -2, -3, -4}), eps);
    EXPECT_QUAT_NEAR(eml::inverse(a) * a, (eml::quat{1, 0, 0, 0}), eps);
    EXPECT_QUAT_NEAR(a * eml::inverse(a), (eml::quat{1, 0, 0, 0}), eps);

    eml::quat b{5, 6, 7, 8};
    EXPECT_QUAT_NEAR((a * b) / b, a, 1e-4f);

    eml::quat c = a * b;
    c /= b;
    EXPECT_QUAT_NEAR(c, a, 1e-4f);
}//()


TEST(r4_quat, compare)
{
    // a == a was false for non normalized quaternions
    eml::quat a{1, 2, 3, 4};
    eml::quat b{5, 6, 7, 8};
    EXPECT_TRUE (a == a);
    EXPECT_FALSE(a == b);
    EXPECT_TRUE (a != b);

    // q and -q are the same rotation
    eml::quat q = eml::rotation_quat_x_deg(30.f);
    EXPECT_TRUE(eml::same_rotation(q, -q));
    EXPECT_FALSE(eml::same_rotation(q, eml::rotation_quat_x_deg(40.f)));
}//()


TEST(r4_quat, rotate_vector)
{
    // quat * vec3 did not compile
    eml::quat qz = eml::rotation_quat_z_deg(90.f);
    EXPECT_VEC3_NEAR(qz * eml::vec3{1, 0, 0}, (eml::vec3{0, 1, 0}), eps);

    eml::quat qx = eml::rotation_quat_x_deg(90.f);
    EXPECT_VEC3_NEAR(qx * eml::vec3{0, 1, 0}, (eml::vec3{0, 0, 1}), eps);

    eml::quat qy = eml::rotation_quat_y_deg(90.f);
    EXPECT_VEC3_NEAR(qy * eml::vec3{0, 0, 1}, (eml::vec3{1, 0, 0}), eps);

    // the product composes the rotations: (a * b) * v == a * (b * v)
    eml::vec3 v{0.3f, -1.2f, 2.f};
    EXPECT_VEC3_NEAR((qz * qx) * v, qz * (qx * v), eps);
}//()


TEST(r4_quat, from_axis)
{
    // the _deg versions called functions that do not exist
    eml::quat q = eml::quaternion_from_axis_deg(eml::vec3{0, 0, 2}, 90.f);
    EXPECT_QUAT_NEAR(q, eml::rotation_quat_z_deg(90.f), eps);

    EXPECT_QUAT_NEAR(eml::rotation_quat_deg(eml::vec3{1, 0, 0}, 60.f), eml::rotation_quat_x_deg(60.f), eps);
    EXPECT_QUAT_NEAR(eml::rotation_quat_rad(eml::vec3{0, 3, 0}, 1.f), eml::rotation_quat_y_rad(1.f), eps);

    eml::quat r = eml::quaternion_from_axis_deg(eml::vec3{1, 2, 3}, 40.f);
    EXPECT_NEAR(eml::length(r), 1.f, eps);
    EXPECT_VEC3_NEAR(eml::get_axis(r), eml::normalize(eml::vec3{1, 2, 3}), eps);
    EXPECT_NEAR(eml::get_angle(r), eml::deg_to_rad(40.f), eps);
}//()


TEST(r4_quat, euler)
{
    eml::quat q = eml::quaternion_from_euler_deg(10.f, 20.f, 30.f);

    // x first, then y, then z
    eml::quat expected = eml::rotation_quat_z_deg(30.f) * eml::rotation_quat_y_deg(20.f) * eml::rotation_quat_x_deg(10.f);
    EXPECT_QUAT_NEAR(q, expected, eps);

    // to_euler is the inverse (it called functions that do not exist)
    EXPECT_VEC3_NEAR(eml::to_euler(q), (eml::vec3{10.f, 20.f, 30.f}), 1e-3f);
    EXPECT_NEAR(eml::to_pitch(q), 10.f, 1e-3f);
    EXPECT_NEAR(eml::to_yaw(q),   20.f, 1e-3f);
    EXPECT_NEAR(eml::to_roll(q),  30.f, 1e-3f);
}//()


TEST(r4_quat, from_angle_between)
{
    // it did not compile
    eml::vec3 a{1, 0, 0};
    eml::vec3 b{0, 2, 0};
    eml::quat q = eml::quaternion_from_angle_between(a, b);
    EXPECT_VEC3_NEAR(q * a, (eml::vec3{0, 1, 0}), eps);

    // same direction: identity
    EXPECT_QUAT_NEAR(eml::quaternion_from_angle_between(a, a * 3.f), eml::quat{}, eps);

    // opposite directions: 180 degrees
    eml::quat o = eml::quaternion_from_angle_between(a, -a);
    EXPECT_VEC3_NEAR(o * a, -a, eps);

    eml::vec3 c = eml::normalize(eml::vec3{1, 2, -3});
    eml::vec3 d = eml::normalize(eml::vec3{-2, 0.5f, 1});
    EXPECT_VEC3_NEAR(eml::quaternion_from_angle_between(c, d) * c, d, eps);
}//()


TEST(r4_quat, to_mat4_matches_rotation)
{
    eml::quat q = eml::quaternion_from_axis_deg(eml::vec3{1, 2, 3}, 40.f);
    eml::mat4 m = eml::to_mat4(q);
    eml::vec3 v{0.5f, -2.f, 1.f};
    EXPECT_VEC3_NEAR(m * v, q * v, eps);

    EXPECT_MAT4_NEAR(eml::to_mat4(eml::rotation_quat_z_deg(90.f)), eml::mat_rotation_z_deg(90.f), eps);
}//()


TEST(r4_quat, unit_base)
{
    eml::quat q = eml::quaternion_from_euler_deg(15.f, -40.f, 70.f);
    EXPECT_VEC3_NEAR(eml::to_vec_side(q),    q * eml::vec3{1, 0, 0}, eps);
    EXPECT_VEC3_NEAR(eml::to_vec_up(q),      q * eml::vec3{0, 1, 0}, eps);
    EXPECT_VEC3_NEAR(eml::to_vec_forward(q), q * eml::vec3{0, 0, 1}, eps);
}//()


TEST(r4_quat, double_precision)
{
    eml::quat_t<double> q = eml::rotation_quat_z_deg(90.0);
    eml::vec3_t<double> v = q * eml::vec3_t<double>{1, 0, 0};
    EXPECT_NEAR(v.x, 0.0, 1e-12);
    EXPECT_NEAR(v.y, 1.0, 1e-12);
}//()
