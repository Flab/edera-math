//
// intersections_3d.h
//

#include "test_utils.h"

using eml_test::eps;

namespace {
    const eml::aabb   unit_box   {eml::vec3{0, 0, 0}, eml::vec3{1, 1, 1}};
    const eml::sphere unit_sphere{eml::vec3{0, 0, 0}, 1.f};
}


TEST(intersections_3d, ray_sphere)
{
    eml::ray r{eml::vec3{-5, 0, 0}, eml::vec3{1, 0, 0}};
    EXPECT_FLOAT_EQ(eml::intersection(r, unit_sphere), 4.f);
    EXPECT_TRUE(eml::hit(r, unit_sphere));       // hit called a function that does not exist

    // from inside
    eml::ray in{eml::vec3{0, 0, 0}, eml::vec3{1, 0, 0}};
    EXPECT_FLOAT_EQ(eml::intersection(in, unit_sphere), 1.f);

    // miss: the square root of a negative number gave NaN
    eml::ray miss{eml::vec3{-5, 3, 0}, eml::vec3{1, 0, 0}};
    EXPECT_FLOAT_EQ(eml::intersection(miss, unit_sphere), -1.f);
    EXPECT_FALSE(eml::hit(miss, unit_sphere));

    // sphere behind the ray
    eml::ray behind{eml::vec3{5, 0, 0}, eml::vec3{1, 0, 0}};
    EXPECT_FALSE(eml::hit(behind, unit_sphere));
}//()


TEST(intersections_3d, ray_aabb)
{
    eml::ray r{eml::vec3{-5, 0.5f, 0.5f}, eml::vec3{1, 0, 0}};
    EXPECT_FLOAT_EQ(eml::intersection(r, unit_box), 4.f);
    EXPECT_TRUE(eml::hit(r, unit_box));

    eml::ray miss{eml::vec3{-5, 3, 0}, eml::vec3{1, 0, 0}};
    EXPECT_FALSE(eml::hit(miss, unit_box));

    eml::ray in{eml::vec3{0, 0, 0}, eml::normalize(eml::vec3{1, 1, 0})};
    EXPECT_NEAR(eml::intersection(in, unit_box), std::sqrt(2.f), eps);
}//()


TEST(intersections_3d, ray_obb)
{
    // dist was a scalar and the function returned inside the loop
    eml::obb o = eml::obb::create(unit_box, eml::rotation_quat_z_deg(45.f));
    eml::ray r{eml::vec3{-5, 0, 0}, eml::vec3{1, 0, 0}};
    EXPECT_NEAR(eml::intersection(r, o), 5.f - std::sqrt(2.f), eps);
    EXPECT_TRUE(eml::hit(r, o));

    eml::ray miss{eml::vec3{-5, 2, 0}, eml::vec3{1, 0, 0}};
    EXPECT_FALSE(eml::hit(miss, o));

    eml::obb axis_aligned{eml::pivot{}, eml::vec3{10, 0, 0}, eml::vec3{1, 1, 1}};
    eml::ray rz{eml::vec3{10, 0, -5}, eml::vec3{0, 0, 1}};
    EXPECT_NEAR(eml::intersection(rz, axis_aligned), 4.f, eps);
}//()


TEST(intersections_3d, ray_plane)
{
    eml::plane p{eml::vec3{0, 1, 0}, 2.f};
    eml::ray r{eml::vec3{0, 10, 0}, eml::vec3{0, -1, 0}};
    EXPECT_FLOAT_EQ(eml::intersection(r, p), 8.f);
    EXPECT_TRUE(eml::hit(r, p));

    eml::ray away{eml::vec3{0, 10, 0}, eml::vec3{0, 1, 0}};
    EXPECT_FALSE(eml::hit(away, p));
}//()


TEST(intersections_3d, ray_point)
{
    eml::ray r{eml::vec3{0, 0, 0}, eml::vec3{1, 0, 0}};
    // it returned true for the points perpendicular to the ray
    EXPECT_TRUE (eml::intersection(r, eml::vec3{3, 0, 0}));
    EXPECT_TRUE (eml::intersection(r, eml::vec3{0, 0, 0}));
    EXPECT_FALSE(eml::intersection(r, eml::vec3{0, 3, 0}));
    EXPECT_FALSE(eml::intersection(r, eml::vec3{-3, 0, 0}));

    EXPECT_VEC3_NEAR(eml::closest(r, eml::vec3{2, 5, 0}), (eml::vec3{2, 0, 0}), eps);
    EXPECT_VEC3_NEAR(eml::closest(r, eml::vec3{-2, 5, 0}), (eml::vec3{0, 0, 0}), eps);
}//()


TEST(intersections_3d, ray_triangle)
{
    // the barycentric coordinates were called with the arguments swapped
    eml::triangle t{eml::vec3{-1, -1, 0}, eml::vec3{1, -1, 0}, eml::vec3{0, 1, 0}};
    eml::ray r{eml::vec3{0, 0, 5}, eml::vec3{0, 0, -1}};
    EXPECT_FLOAT_EQ(eml::intersection(r, t), 5.f);
    EXPECT_TRUE(eml::hit(r, t));

    eml::ray miss{eml::vec3{3, 0, 5}, eml::vec3{0, 0, -1}};
    EXPECT_FALSE(eml::hit(miss, t));

    eml::ray parallel{eml::vec3{0, 0, 5}, eml::vec3{1, 0, 0}};
    EXPECT_FALSE(eml::hit(parallel, t));
}//()


TEST(intersections_3d, point_shapes)
{
    // point - line: closest assigned p0 to p1
    eml::line l{eml::vec3{0, 0, 0}, eml::vec3{4, 0, 0}};
    EXPECT_VEC3_NEAR(eml::closest(eml::vec3{2, 3, 0}, l), (eml::vec3{2, 0, 0}), eps);
    EXPECT_VEC3_NEAR(eml::closest(l, eml::vec3{9, 3, 0}), (eml::vec3{4, 0, 0}), eps);
    EXPECT_TRUE (eml::intersection(l, eml::vec3{1, 0, 0}));
    EXPECT_FALSE(eml::intersection(eml::vec3{1, 1, 0}, l));

    // point - sphere
    EXPECT_TRUE (eml::intersection(eml::vec3{0.5f, 0, 0}, unit_sphere));
    EXPECT_FALSE(eml::intersection(unit_sphere, eml::vec3{2, 0, 0}));
    EXPECT_VEC3_NEAR(eml::closest(eml::vec3{5, 0, 0}, unit_sphere), (eml::vec3{1, 0, 0}), eps);

    // point - aabb: closest(aabb, point) returned bool
    EXPECT_TRUE (eml::intersection(eml::vec3{1, 1, 1}, unit_box));
    EXPECT_TRUE (eml::intersection(eml::vec3{-1, -1, -1}, unit_box));     // the min face was excluded
    EXPECT_FALSE(eml::intersection(unit_box, eml::vec3{2, 0, 0}));
    EXPECT_VEC3_NEAR(eml::closest(unit_box, eml::vec3{5, 0.5f, -7}), (eml::vec3{1, 0.5f, -1}), eps);

    // point - obb: the y axis was not tested
    eml::obb o{eml::pivot{}, eml::vec3{0, 0, 0}, eml::vec3{1, 1, 1}};
    EXPECT_TRUE (eml::intersection(eml::vec3{0.5f, 0.5f, 0.5f}, o));
    EXPECT_FALSE(eml::intersection(eml::vec3{0, 5, 0}, o));
    EXPECT_VEC3_NEAR(eml::closest(o, eml::vec3{0, 5, 0}), (eml::vec3{0, 1, 0}), eps);

    // point - plane: closest returned (p - n) * d
    eml::plane p{eml::vec3{0, 1, 0}, 2.f};
    EXPECT_TRUE (eml::intersection(eml::vec3{7, 2, -3}, p));
    EXPECT_FALSE(eml::intersection(p, eml::vec3{7, 3, -3}));
    EXPECT_VEC3_NEAR(eml::closest(p, eml::vec3{7, 9, -3}), (eml::vec3{7, 2, -3}), eps);
    EXPECT_EQ(eml::classify(p, eml::vec3{0, 5, 0}),  1);
    EXPECT_EQ(eml::classify(eml::vec3{0, 1, 0}, p), -1);   // the distance of the plane was ignored
    EXPECT_EQ(eml::classify(p, eml::vec3{0, 2, 0}),  0);

    // point - triangle
    eml::triangle t{eml::vec3{0, 0, 0}, eml::vec3{2, 0, 0}, eml::vec3{0, 2, 0}};
    EXPECT_TRUE (eml::intersection(eml::vec3{0.5f, 0.5f, 0}, t));
    EXPECT_FALSE(eml::intersection(t, eml::vec3{2, 2, 0}));
    EXPECT_VEC3_NEAR(eml::closest(eml::vec3{0.5f, 0.5f, 3}, t), (eml::vec3{0.5f, 0.5f, 0}), eps);
    EXPECT_VEC3_NEAR(eml::closest(t, eml::vec3{3, -1, 0}), (eml::vec3{2, 0, 0}), eps);
    // a point on the extension of an edge was inside
    EXPECT_FALSE(eml::intersection(t, eml::vec3{3, -1, 0}));
    EXPECT_FALSE(eml::intersection(t, eml::vec3{-1, 0, 0}));
    EXPECT_TRUE (eml::intersection(t, eml::vec3{1, 1, 0}));     // on the edge
    EXPECT_TRUE (eml::intersection(t, eml::vec3{0, 0, 0}));     // on a vertex
}//()


TEST(intersections_3d, line_shapes)
{
    eml::line through{eml::vec3{-5, 0, 0}, eml::vec3{5, 0, 0}};
    eml::line away   {eml::vec3{-5, 5, 0}, eml::vec3{5, 5, 0}};
    eml::line inside {eml::vec3{-0.1f, 0, 0}, eml::vec3{0.1f, 0, 0}};

    // line - sphere: intersection(sphere, line) called itself
    EXPECT_TRUE (eml::intersection(through, unit_sphere));
    EXPECT_TRUE (eml::intersection(unit_sphere, through));
    EXPECT_FALSE(eml::intersection(unit_sphere, away));

    // line - aabb
    EXPECT_TRUE (eml::intersection(through, unit_box));
    EXPECT_TRUE (eml::intersection(unit_box, inside));
    EXPECT_FALSE(eml::intersection(away, unit_box));

    // line - obb
    eml::obb o = eml::obb::create(unit_box, eml::rotation_quat_z_deg(45.f));
    EXPECT_TRUE (eml::intersection(through, o));
    EXPECT_TRUE (eml::intersection(o, inside));
    EXPECT_FALSE(eml::intersection(away, o));

    // line - plane
    eml::plane p{eml::vec3{1, 0, 0}, 0.f};
    EXPECT_TRUE (eml::intersection(through, p));
    EXPECT_FALSE(eml::intersection(p, eml::line{eml::vec3{1, 0, 0}, eml::vec3{2, 0, 0}}));
    EXPECT_EQ(eml::classify(p, through), 0);
    EXPECT_EQ(eml::classify(eml::line{eml::vec3{1, 0, 0}, eml::vec3{2, 0, 0}}, p), 1);
    EXPECT_EQ(eml::classify(p, eml::line{eml::vec3{-1, 0, 0}, eml::vec3{-2, 0, 0}}), -1);

    // line - triangle
    eml::triangle t{eml::vec3{-1, -1, 0}, eml::vec3{1, -1, 0}, eml::vec3{0, 1, 0}};
    EXPECT_TRUE (eml::intersection(eml::line{eml::vec3{0, 0, 1}, eml::vec3{0, 0, -1}}, t));
    EXPECT_FALSE(eml::intersection(t, eml::line{eml::vec3{0, 0, 3}, eml::vec3{0, 0, 1}}));
}//()


TEST(intersections_3d, sphere_shapes)
{
    // sphere - sphere compared the distance with the square of one radius
    EXPECT_TRUE (eml::intersection(unit_sphere, eml::sphere{eml::vec3{1.5f, 0, 0}, 1.f}));
    EXPECT_FALSE(eml::intersection(unit_sphere, eml::sphere{eml::vec3{2.5f, 0, 0}, 1.f}));
    EXPECT_TRUE (eml::intersection(unit_sphere, eml::sphere{eml::vec3{5, 0, 0}, 4.5f}));

    // sphere - aabb: intersection(aabb, sphere) called itself
    EXPECT_TRUE (eml::intersection(eml::sphere{eml::vec3{1.5f, 0, 0}, 1.f}, unit_box));
    EXPECT_TRUE (eml::intersection(unit_box, eml::sphere{eml::vec3{1.5f, 0, 0}, 1.f}));
    EXPECT_FALSE(eml::intersection(unit_box, eml::sphere{eml::vec3{2, 2, 0}, 1.f}));

    // sphere - obb
    eml::obb o = eml::obb::create(unit_box, eml::rotation_quat_z_deg(45.f));
    EXPECT_TRUE (eml::intersection(eml::sphere{eml::vec3{2, 0, 0}, 0.7f}, o));
    EXPECT_FALSE(eml::intersection(o, eml::sphere{eml::vec3{2, 0, 0}, 0.5f}));

    // sphere - plane
    eml::plane p{eml::vec3{0, 1, 0}, 2.f};
    EXPECT_TRUE (eml::intersection(eml::sphere{eml::vec3{0, 2.5f, 0}, 1.f}, p));
    EXPECT_FALSE(eml::intersection(p, eml::sphere{eml::vec3{0, 0, 0}, 1.f}));

    // sphere - triangle
    eml::triangle t{eml::vec3{-1, -1, 0}, eml::vec3{1, -1, 0}, eml::vec3{0, 1, 0}};
    EXPECT_TRUE (eml::intersection(eml::sphere{eml::vec3{0, 0, 0.5f}, 1.f}, t));
    EXPECT_FALSE(eml::intersection(t, eml::sphere{eml::vec3{0, 0, 2}, 1.f}));
}//()


TEST(intersections_3d, boxes)
{
    eml::aabb b2{eml::vec3{1.5f, 0, 0}, eml::vec3{1, 1, 1}};
    eml::aabb far{eml::vec3{5, 0, 0}, eml::vec3{1, 1, 1}};
    eml::aabb small{eml::vec3{0, 0, 0}, eml::vec3{0.5f, 0.5f, 0.5f}};

    EXPECT_TRUE (eml::intersection(unit_box, b2));
    EXPECT_FALSE(eml::intersection(unit_box, far));
    EXPECT_TRUE (eml::is_inside(small, unit_box));
    EXPECT_FALSE(eml::is_inside(unit_box, small));

    // aabb - obb: the cross axes were computed from the same box
    eml::obb o = eml::obb::create(eml::aabb{eml::vec3{2.3f, 0, 0}, eml::vec3{1, 1, 1}}, eml::rotation_quat_z_deg(45.f));
    EXPECT_TRUE (eml::intersection(unit_box, o));
    eml::obb o2 = eml::obb::create(eml::aabb{eml::vec3{2.5f, 0, 0}, eml::vec3{1, 1, 1}}, eml::rotation_quat_z_deg(45.f));
    EXPECT_FALSE(eml::intersection(o2, unit_box));

    // obb - obb
    eml::obb a = eml::obb::create(unit_box, eml::rotation_quat_z_deg(45.f));
    EXPECT_TRUE (eml::intersection(a, o));
    eml::obb c = eml::obb::create(eml::aabb{eml::vec3{2.9f, 0, 0}, eml::vec3{1, 1, 1}}, eml::rotation_quat_z_deg(45.f));
    EXPECT_FALSE(eml::intersection(a, c));

    // aabb - plane
    eml::plane p{eml::vec3{0, 1, 0}, 0.5f};
    EXPECT_TRUE (eml::intersection(unit_box, p));
    EXPECT_FALSE(eml::intersection(eml::plane{eml::vec3{0, 1, 0}, 3.f}, unit_box));
}//()


TEST(intersections_3d, plane_classify)
{
    // plane - plane did not compile
    eml::plane a{eml::vec3{0, 1, 0}, 0.f};
    EXPECT_TRUE (eml::intersection(a, eml::plane{eml::vec3{1, 0, 0}, 0.f}));
    EXPECT_FALSE(eml::intersection(a, eml::plane{eml::vec3{0, 1, 0}, 5.f}));

    // plane - aabb: the distance of the plane had the wrong sign
    eml::plane p{eml::vec3{0, 1, 0}, 3.f};
    EXPECT_FLOAT_EQ(eml::classify(p, unit_box), -2.f);
    EXPECT_FLOAT_EQ(eml::classify(eml::aabb{eml::vec3{0, 3, 0}, eml::vec3{1, 1, 1}}, p), 0.f);
    EXPECT_FLOAT_EQ(eml::classify(p, eml::aabb{eml::vec3{0, 6, 0}, eml::vec3{1, 1, 1}}), 2.f);

    // plane - obb: it multiplied a pivot by a vector
    eml::obb o = eml::obb::create(unit_box, eml::rotation_quat_z_deg(45.f));
    EXPECT_NEAR(eml::classify(p, o), -(3.f - std::sqrt(2.f)), eps);
    EXPECT_FLOAT_EQ(eml::classify(o, eml::plane{eml::vec3{0, 1, 0}, 0.f}), 0.f);
}//()


TEST(intersections_3d, triangles)
{
    eml::triangle t{eml::vec3{-1, -1, 0}, eml::vec3{1, -1, 0}, eml::vec3{0, 1, 0}};

    // triangle - aabb
    EXPECT_TRUE (eml::intersection(t, eml::aabb{eml::vec3{0, 0, 0.5f}, eml::vec3{1, 1, 1}}));
    EXPECT_FALSE(eml::intersection(eml::aabb{eml::vec3{0, 0, 3}, eml::vec3{1, 1, 1}}, t));
    EXPECT_FALSE(eml::intersection(t, eml::aabb{eml::vec3{2, 2, 0}, eml::vec3{0.5f, 0.5f, 0.5f}}));

    // triangle - obb
    eml::obb o = eml::obb::create(eml::aabb{eml::vec3{0, 0, 0.5f}, eml::vec3{1, 1, 1}}, eml::rotation_quat_x_deg(30.f));
    EXPECT_TRUE (eml::intersection(t, o));
    eml::obb o2 = eml::obb::create(eml::aabb{eml::vec3{0, 0, 3}, eml::vec3{1, 1, 1}}, eml::rotation_quat_x_deg(30.f));
    EXPECT_FALSE(eml::intersection(o2, t));

    // triangle - plane (it called a function that does not exist)
    EXPECT_TRUE (eml::intersection(t, eml::plane{eml::vec3{0, 1, 0}, 0.f}));
    EXPECT_FALSE(eml::intersection(eml::plane{eml::vec3{0, 1, 0}, 3.f}, t));

    // triangle - triangle
    eml::triangle crossing{eml::vec3{0, 0, -1}, eml::vec3{0, 0, 1}, eml::vec3{0, 2, 0}};
    eml::triangle above   {eml::vec3{-1, -1, 2}, eml::vec3{1, -1, 2}, eml::vec3{0, 1, 2}};
    EXPECT_TRUE (eml::intersection(t, crossing));
    EXPECT_FALSE(eml::intersection(t, above));
}//()


TEST(intersections_3d, frustum)
{
    eml::mat4 proj = eml::perspective(90.f, 1.f, 1.f, 10.f);
    eml::frustum f = eml::frustum::create(proj);

    // point
    EXPECT_TRUE (eml::intersection(f, eml::vec3{0, 0, -5}));
    EXPECT_FALSE(eml::intersection(eml::vec3{0, 0, 5}, f));      // behind
    EXPECT_FALSE(eml::intersection(f, eml::vec3{0, 0, -20}));    // beyond far
    EXPECT_FALSE(eml::intersection(f, eml::vec3{8, 0, -5}));     // outside on the side

    // line
    EXPECT_TRUE (eml::intersection(f, eml::line{eml::vec3{0, 0, 5}, eml::vec3{0, 0, -5}}));
    EXPECT_FALSE(eml::intersection(eml::line{eml::vec3{0, 0, 5}, eml::vec3{0, 0, 2}}, f));

    // sphere
    EXPECT_TRUE (eml::intersection(f, eml::sphere{eml::vec3{0, 0, -5}, 1.f}));
    EXPECT_TRUE (eml::intersection(eml::sphere{eml::vec3{0, 0, -0.5f}, 1.f}, f));   // touches the near plane
    EXPECT_FALSE(eml::intersection(f, eml::sphere{eml::vec3{0, 0, 5}, 1.f}));

    // aabb
    EXPECT_TRUE (eml::intersection(f, eml::aabb{eml::vec3{0, 0, -5}, eml::vec3{1, 1, 1}}));
    EXPECT_FALSE(eml::intersection(eml::aabb{eml::vec3{0, 0, 5}, eml::vec3{1, 1, 1}}, f));

    // obb
    eml::obb o = eml::obb::create(eml::aabb{eml::vec3{0, 0, -5}, eml::vec3{1, 1, 1}}, eml::rotation_quat_y_deg(30.f));
    EXPECT_TRUE (eml::intersection(f, o));
    eml::obb o2 = eml::obb::create(eml::aabb{eml::vec3{0, 0, 5}, eml::vec3{1, 1, 1}}, eml::rotation_quat_y_deg(30.f));
    EXPECT_FALSE(eml::intersection(o2, f));

    // with a camera
    eml::mat4 view = eml::mat_lookat(eml::vec3{0, 0, 20}, eml::vec3{0, 0, 0}, eml::vec3{0, 1, 0});
    eml::frustum fv = eml::frustum::create(proj * view);
    EXPECT_TRUE (eml::intersection(fv, eml::vec3{0, 0, 15}));
    EXPECT_FALSE(eml::intersection(fv, eml::vec3{0, 0, 0}));
}//()
