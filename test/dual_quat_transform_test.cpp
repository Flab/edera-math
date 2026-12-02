//
// dual_quat.h and transform.h
//

#include "test_utils.h"

using eml_test::eps;


TEST(r4_dual_quat, default_is_identity)
{
    // the dual part was (1, 0, 0, 0)
    eml::dual_quat dq;
    EXPECT_QUAT_NEAR(dq.r, (eml::quat{1, 0, 0, 0}), 0.f);
    EXPECT_QUAT_NEAR(dq.d, (eml::quat{0, 0, 0, 0}), 0.f);
    EXPECT_MAT4_NEAR(eml::to_mat4(dq), eml_test::identity(), eps);
}//()


TEST(r4_dual_quat, rotation_displacement)
{
    eml::quat r = eml::quaternion_from_axis_deg(eml::vec3{1, 1, 0}, 70.f);
    eml::vec3 t{3, -1, 2};

    // it read the quaternion with the wrong layout and did not compile
    eml::dual_quat dq = eml::rot_disp_to_dual_quat(r, t);
    EXPECT_QUAT_NEAR(eml::get_rotation(dq), r, eps);
    EXPECT_VEC3_NEAR(eml::get_displacement(dq), t, eps);

    // to_mat4 had no return
    eml::vec3 p{0.5f, 2.f, -1.f};
    eml::mat4 m = eml::to_mat4(dq);
    EXPECT_VEC3_NEAR(m * p, (r * p) + t, eps);
    EXPECT_VEC3_NEAR(dq * p, (r * p) + t, eps);
}//()


TEST(r4_dual_quat, product_composes)
{
    // the product multiplied the parts one by one
    eml::dual_quat a = eml::rot_disp_to_dual_quat(eml::rotation_quat_z_deg(90.f), eml::vec3{1, 0, 0});
    eml::dual_quat b = eml::rot_disp_to_dual_quat(eml::rotation_quat_x_deg(45.f), eml::vec3{0, 2, 0});
    eml::vec3 p{1, 2, 3};

    EXPECT_VEC3_NEAR((a * b) * p, a * (b * p), eps);
    EXPECT_MAT4_NEAR(eml::to_mat4(a * b), eml::to_mat4(a) * eml::to_mat4(b), eps);

    eml::dual_quat c = a;
    c *= b;
    EXPECT_VEC3_NEAR(c * p, a * (b * p), eps);

    // conjugate of a unit dual quaternion: the inverse transformation
    eml::dual_quat inv{eml::conjugate(a.r), eml::conjugate(a.d)};
    EXPECT_VEC3_NEAR((inv * a) * p, p, eps);
    EXPECT_QUAT_NEAR(eml::conjugate(a).r, inv.r, 0.f);
}//()


TEST(r4_dual_quat, linear_ops)
{
    eml::dual_quat a{1, 2, 3, 4, 5, 6, 7, 8};
    eml::dual_quat b{1, 1, 1, 1, 1, 1, 1, 1};
    eml::dual_quat s = a + b;
    EXPECT_QUAT_NEAR(s.r, (eml::quat{2, 3, 4, 5}), eps);
    EXPECT_QUAT_NEAR(s.d, (eml::quat{6, 7, 8, 9}), eps);
    s -= b;
    EXPECT_QUAT_NEAR(s.r, a.r, eps);
    s += b;
    EXPECT_QUAT_NEAR((s - b).d, a.d, eps);
    EXPECT_QUAT_NEAR((a * 2.f).d, (eml::quat{10, 12, 14, 16}), eps);
    s = a;
    s *= 2.f;
    EXPECT_QUAT_NEAR(s.r, (eml::quat{2, 4, 6, 8}), eps);

    eml::dual_quat n = eml::normalize(a);
    EXPECT_NEAR(eml::length(n.r), 1.f, eps);
}//()


TEST(r4_transform, to_mat4)
{
    eml::transform t{eml::quaternion_from_euler_deg(20.f, 0.f, 45.f), eml::vec3{1, 2, 3}, eml::vec3{2, 2, 2}};
    eml::vec3 p{1, -1, 0.5f};

    // to_mat4 assigned a vec3 to a vec4
    EXPECT_VEC3_NEAR(eml::to_mat4(t) * p, eml::transform_point(t, p), eps);
    EXPECT_VEC3_NEAR(eml::transform_vector(t, p), t.rotation * (p * 2.f), eps);
}//()


TEST(r4_transform, from_mat4)
{
    // it used an undeclared variable and passed vec4 as vec3
    eml::transform t{eml::quaternion_from_euler_deg(20.f, 30.f, 45.f), eml::vec3{1, 2, 3}, eml::vec3{2, 3, 4}};
    eml::mat4 m = eml::to_mat4(t);

    eml::transform r = eml::transform_from_mat4(m);
    EXPECT_TRUE(eml::same_rotation(r.rotation, t.rotation, 1e-5f));
    EXPECT_VEC3_NEAR(r.position, t.position, eps);
    EXPECT_VEC3_NEAR(r.scale, t.scale, 1e-4f);

    eml::transform r2 = eml::transform_from_mat4(eml::to_ptr(m));
    EXPECT_VEC3_NEAR(r2.position, t.position, eps);
}//()


TEST(r4_transform, dual_quaternion)
{
    // to_dual_quat had no return, transform_from_dual_quaternion multiplied in the wrong order
    eml::transform t{eml::quaternion_from_euler_deg(10.f, -20.f, 60.f), eml::vec3{4, 5, -6}, eml::vec3{1, 1, 1}};
    eml::dual_quat dq = eml::to_dual_quat(t);
    eml::vec3 p{1, 2, 3};
    EXPECT_VEC3_NEAR(dq * p, eml::transform_point(t, p), eps);

    eml::transform back = eml::transform_from_dual_quaternion(dq);
    EXPECT_TRUE(eml::almost_equal(back, t, 1e-5f));
}//()


TEST(r4_transform, inverse_combine)
{
    eml::transform parent{eml::rotation_quat_z_deg(90.f), eml::vec3{10, 0, 0}, eml::vec3{2, 2, 2}};
    eml::transform child {eml::rotation_quat_x_deg(30.f), eml::vec3{0, 1, 0}, eml::vec3{3, 3, 3}};
    eml::vec3 p{1, 2, 3};

    // the rotations were multiplied in the wrong order
    eml::transform world = eml::combine(parent, child);
    EXPECT_VEC3_NEAR(eml::transform_point(world, p),
                     eml::transform_point(parent, eml::transform_point(child, p)), 1e-4f);

    eml::transform inv = eml::inverse(parent);
    EXPECT_VEC3_NEAR(eml::transform_point(inv, eml::transform_point(parent, p)), p, 1e-5f);

    EXPECT_TRUE (eml::almost_equal(parent, parent));
    EXPECT_FALSE(eml::almost_equal(parent, child));
}//()
