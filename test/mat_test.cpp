//
// mat.h
//

#include "test_utils.h"

using eml_test::eps;


TEST(r4_mat, mat2_ops)
{
    eml::mat2 a{1, 2, 3, 4};          // columns (1,2) and (3,4)
    eml::mat2 b{5, 6, 7, 8};

    // == was always false
    EXPECT_TRUE (a == a);
    EXPECT_FALSE(a == b);
    EXPECT_TRUE (a != b);

    EXPECT_TRUE((a + b) == (eml::mat2{6, 8, 10, 12}));
    EXPECT_TRUE((b - a) == (eml::mat2{4, 4, 4, 4}));
    EXPECT_TRUE((a * 2.f) == (eml::mat2{2, 4, 6, 8}));
    EXPECT_TRUE((a / 2.f) == (eml::mat2{0.5f, 1, 1.5f, 2}));

    // [1 3] [5 7]   [23 31]
    // [2 4] [6 8] = [34 46]
    EXPECT_TRUE((a * b) == (eml::mat2{23, 34, 31, 46}));
    EXPECT_VEC2_NEAR(a * eml::vec2{1, 1}, (eml::vec2{4, 6}), eps);

    eml::mat2 c = a;
    c *= b;
    EXPECT_TRUE(c == a * b);
    c = a;
    c /= 2.f;                         // -= with a scalar used to divide
    EXPECT_TRUE(c == (eml::mat2{0.5f, 1, 1.5f, 2}));
    c = a;
    c += b;
    c -= b;
    EXPECT_TRUE(c == a);

    EXPECT_FLOAT_EQ(eml::determinant(a), -2.f);
    EXPECT_FLOAT_EQ(eml::trace(a), 5.f);
    EXPECT_TRUE(eml::almost_equal(a * eml::inverse(a), eml::mat2_identity<float>()));
    EXPECT_TRUE(eml::almost_equal(a / a, eml::mat2_identity<float>()));
    EXPECT_TRUE(eml::transpose(a) == (eml::mat2{1, 3, 2, 4}));
}//()


TEST(r4_mat, mat2_rotation)
{
    eml::vec2 v = eml::mat2d_rotation_deg(90.f) * eml::vec2{1, 0};
    EXPECT_VEC2_NEAR(v, (eml::vec2{0, 1}), eps);
}//()


TEST(r4_mat, mat3_ops)
{
    eml::mat3 a{1, 2, 3,
                4, 5, 6,
                7, 8, 10};

    // operator = copied only 3 elements
    eml::mat3 b;
    b = a;
    EXPECT_TRUE(b == a);
    EXPECT_EQ(b.e[8], 10.f);

    EXPECT_FLOAT_EQ(eml::determinant(a), -3.f);
    EXPECT_FLOAT_EQ(eml::trace(a), 16.f);
    EXPECT_TRUE(eml::transpose(eml::transpose(a)) == a);
    EXPECT_TRUE(a * eml::mat3_identity<float>() == a);
    EXPECT_VEC3_NEAR(a * eml::vec3{1, 0, 0}, (eml::vec3{1, 4, 7}), eps);
    EXPECT_FLOAT_EQ(a.at(2, 1), 8.f);
}//()


TEST(r4_mat, mat4_compare)
{
    eml::mat4 i = eml_test::identity();
    eml::mat4 t = eml::translation(1.f, 2.f, 3.f);
    EXPECT_TRUE (i == i);
    EXPECT_FALSE(i == t);
    EXPECT_TRUE (i != t);
    EXPECT_TRUE (eml::almost_equal(i, i));
}//()


TEST(r4_mat, mat4_ops)
{
    eml::mat4 t = eml::translation(1.f, 2.f, 3.f);
    eml::mat4 s = eml::scale(2.f, 3.f, 4.f);

    EXPECT_VEC4_NEAR(t * eml::vec4{0, 0, 0, 1}, (eml::vec4{1, 2, 3, 1}), eps);
    EXPECT_VEC4_NEAR(t * eml::vec4{1, 1, 1, 0}, (eml::vec4{1, 1, 1, 0}), eps);

    // mat4 * vec3 did not compile: it transforms the point
    EXPECT_VEC3_NEAR(t * eml::vec3{0, 0, 0}, (eml::vec3{1, 2, 3}), eps);
    EXPECT_VEC3_NEAR((t * s) * eml::vec3{1, 1, 1}, (eml::vec3{3, 5, 7}), eps);

    EXPECT_MAT4_NEAR(t + t - t, t, eps);
    EXPECT_MAT4_NEAR((t * 2.f) / 2.f, t, eps);

    eml::mat4 m = t;
    m *= s;
    EXPECT_MAT4_NEAR(m, t * s, eps);
    m /= s;
    EXPECT_MAT4_NEAR(m, t, eps);
    m += t;
    m -= t;
    EXPECT_MAT4_NEAR(m, t, eps);
    m *= 3.f;
    m /= 3.f;
    EXPECT_MAT4_NEAR(m, t, eps);

    EXPECT_FLOAT_EQ(eml::trace(s), 10.f);
    EXPECT_MAT4_NEAR(eml::transpose(eml::transpose(t)), t, 0.f);
    EXPECT_MAT4_NEAR(eml::translation(eml::vec3{1, 2, 3}), t, 0.f);
    EXPECT_MAT4_NEAR(eml::scale(eml::vec3{2, 3, 4}), s, 0.f);
}//()


TEST(r4_mat, mat4_determinant_inverse)
{
    eml::mat4 m = eml::translation(1.f, 2.f, 3.f) * eml::mat_rotation_x_rad(0.7f) * eml::scale(2.f, 3.f, 4.f);
    EXPECT_NEAR(eml::determinant(m), 24.f, 1e-4f);
    EXPECT_MAT4_NEAR(m * eml::inverse(m), eml_test::identity(), 1e-5f);
    EXPECT_MAT4_NEAR(eml::inverse(m) * m, eml_test::identity(), 1e-5f);
    EXPECT_MAT4_NEAR(m / m, eml_test::identity(), 1e-5f);

    eml::mat4 g{2, 1, 0, 3,
                1, 4, 1, 0,
                0, 2, 5, 1,
                1, 0, 1, 6};
    EXPECT_MAT4_NEAR(g * eml::inverse(g), eml_test::identity(), 1e-5f);
}//()


TEST(r4_mat, rotations)
{
    // the _deg versions called functions that do not exist
    EXPECT_VEC3_NEAR(eml::mat_rotation_x_deg(90.f) * eml::vec3{0, 1, 0}, (eml::vec3{0, 0, 1}), eps);
    EXPECT_VEC3_NEAR(eml::mat_rotation_y_deg(90.f) * eml::vec3{0, 0, 1}, (eml::vec3{1, 0, 0}), eps);
    EXPECT_VEC3_NEAR(eml::mat_rotation_z_deg(90.f) * eml::vec3{1, 0, 0}, (eml::vec3{0, 1, 0}), eps);

    // arbitrary axis: the axis was normalized with 1/|a|^2 instead of 1/|a|
    eml::vec3 axis{1, 2, 3};
    EXPECT_MAT4_NEAR(eml::mat_rotation_deg(axis, 40.f), eml::to_mat4(eml::quaternion_from_axis_deg(axis, 40.f)), eps);
    EXPECT_MAT4_NEAR(eml::mat_rotation_rad(eml::vec3{0, 0, 5}, 0.3f), eml::mat_rotation_z_rad(0.3f), eps);
}//()


TEST(r4_mat, yaw_pitch_roll)
{
    // roll (z) first, then pitch (x), then yaw (y)
    eml::mat4 m = eml::mat_yaw_pitch_roll_deg(20.f, 10.f, 30.f);
    eml::quat q = eml::rotation_quat_y_deg(20.f) * eml::rotation_quat_x_deg(10.f) * eml::rotation_quat_z_deg(30.f);
    EXPECT_MAT4_NEAR(m, eml::to_mat4(q), eps);

    // orthonormal
    EXPECT_NEAR(eml::determinant(m), 1.f, eps);
}//()


TEST(r4_mat, lookat)
{
    // it did not compile
    eml::vec3 eye{0, 0, 5};
    eml::mat4 v = eml::mat_lookat(eye, eml::vec3{0, 0, 0}, eml::vec3{0, 1, 0});

    // the eye goes to the origin, the target on -z
    EXPECT_VEC3_NEAR(v * eye, (eml::vec3{0, 0, 0}), eps);
    EXPECT_VEC3_NEAR(v * eml::vec3{0, 0, 0}, (eml::vec3{0, 0, -5}), eps);
    EXPECT_VEC3_NEAR(v * eml::vec3{1, 0, 5}, (eml::vec3{1, 0, 0}), eps);
}//()


TEST(r4_mat, ortho)
{
    // the two overloads were ambiguous
    eml::mat4 o = eml::ortho(-2.f, 2.f, -1.f, 1.f);
    EXPECT_VEC3_NEAR(o * eml::vec3{2, 1, 0}, (eml::vec3{1, 1, 0}), eps);

    // depth: near -> -1, far -> 1
    eml::mat4 o2 = eml::ortho(0.f, 10.f, 0.f, 10.f, 1.f, 100.f);
    EXPECT_NEAR((o2 * eml::vec3{0, 0, -1}).z,   -1.f, eps);
    EXPECT_NEAR((o2 * eml::vec3{0, 0, -100}).z,  1.f, eps);
}//()


TEST(r4_mat, perspective_projection)
{
    eml::mat4 p = eml::perspective(60.f, 1.f, 0.1f, 100.f);
    EXPECT_NEAR(p.r1.y, 1.7320508f, eps);

    // projection is the same with the fov in radians
    EXPECT_MAT4_NEAR(eml::projection(eml::deg_to_rad(60.f), 1.f, 0.1f, 100.f), p, eps);

    // near -> -1, far -> 1
    eml::vec4 n = p * eml::vec4{0, 0, -0.1f, 1};
    eml::vec4 f = p * eml::vec4{0, 0, -100.f, 1};
    EXPECT_NEAR(n.z / n.w, -1.f, 1e-4f);
    EXPECT_NEAR(f.z / f.w,  1.f, 1e-4f);
}//()


TEST(r4_mat, unproject)
{
    eml::mat4 proj = eml::perspective(60.f, 1.f, 0.1f, 100.f);
    eml::mat4 view = eml::mat_lookat(eml::vec3{0, 0, 5}, eml::vec3{0, 0, 0}, eml::vec3{0, 1, 0});
    eml::vec4 viewport{0, 0, 800, 800};

    // the center of the window on the near plane is in front of the camera
    eml::vec3 p = eml::unproject(proj, view, viewport, eml::vec3{400, 400, 0});
    EXPECT_VEC3_NEAR(p, (eml::vec3{0, 0, 4.9f}), 1e-4f);
}//()


TEST(r4_mat, compose_decompose)
{
    eml::quat r = eml::quaternion_from_euler_deg(10.f, 50.f, -30.f);
    eml::vec3 t{1, -2, 3};
    eml::vec3 s{2, 3, 4};

    // compose assigned a vec3 to a vec4
    eml::mat4 m;
    eml::mat_compose(m, r, t, s);

    eml::quat rr;
    eml::vec3 tt, ss, sk;
    eml::mat_decompose(m, rr, tt, ss, sk);
    EXPECT_TRUE(eml::same_rotation(rr, r, 1e-5f));
    EXPECT_VEC3_NEAR(tt, t, eps);
    EXPECT_VEC3_NEAR(ss, s, 1e-4f);
    EXPECT_VEC3_NEAR(sk, (eml::vec3{0, 0, 0}), 1e-5f);

    // from a float array (it called a function that does not exist)
    eml::mat_decompose(eml::to_ptr(m), rr, tt, ss, sk);
    EXPECT_TRUE(eml::same_rotation(rr, r, 1e-5f));
    EXPECT_VEC3_NEAR(tt, t, eps);
}//()


TEST(r4_mat, covariance_jacobi_eigen)
{
    // these functions did not compile
    eml::vec3 pts[] = {{-10, -1, 0}, {-5, -0.5f, 0.1f}, {0, 0, 0}, {5, 0.5f, -0.1f}, {10, 1, 0}};

    eml::mat3 cv = eml::mat_covariance(pts, 5);
    EXPECT_NEAR(cv.at(0, 0), 50.f, 1e-4f);     // variance of x (the mean is subtracted)
    EXPECT_NEAR(cv.at(0, 1), cv.at(1, 0), 0.f);

    eml::mat3 a = cv;
    eml::mat3 v;
    eml::mat_jacobi(a, v, 50);
    // a is diagonal, v orthonormal and v * a * v^T == cv
    EXPECT_NEAR(a.at(0, 1), 0.f, 1e-4f);
    EXPECT_NEAR(a.at(0, 2), 0.f, 1e-4f);
    EXPECT_NEAR(a.at(1, 2), 0.f, 1e-4f);
    EXPECT_TRUE(eml::almost_equal(v * a * eml::transpose(v), cv, 1e-3f));

    // the principal axis is along (10, 1, 0)
    eml::vec3 ev = eml::mat_eigen_vector(pts, 5, 50);
    EXPECT_NEAR(eml::abs(eml::dot(ev, eml::normalize(eml::vec3{10, 1, 0}))), 1.f, 1e-4f);
}//()


TEST(r4_mat, cramer)
{
    eml::mat3 a{2, 1, 0,
                1, 3, 1,
                0, 1, 4};
    eml::vec3 x = eml::mat_cramer_solver(a, eml::vec3{1, 2, 3});
    EXPECT_VEC3_NEAR(a * x, (eml::vec3{1, 2, 3}), eps);

    // singular: zero
    eml::mat3 s{1, 2, 3,
                2, 4, 6,
                0, 0, 1};
    EXPECT_VEC3_NEAR(eml::mat_cramer_solver(s, eml::vec3{1, 2, 3}), (eml::vec3{0, 0, 0}), 0.f);
}//()
