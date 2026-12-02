//
// shapes: points, line, ray, plane, sphere, triangle, bounding boxes, axis, frustum, circle, rectangle
//

#include "test_utils.h"

using eml_test::eps;


TEST(r4_shapes, points)
{
    eml::points<3> p;
    p[1] = eml::vec3{1, 2, 3};
    eml::points<3> c = p;
    EXPECT_VEC3_NEAR(c[1], (eml::vec3{1, 2, 3}), 0.f);
    EXPECT_EQ(c.data()[4], 1.f);   // vec3 is padded to 4 components
}//()


TEST(r4_shapes, line)
{
    eml::line l{eml::vec3{0, 0, 0}, eml::vec3{3, 4, 0}};
    EXPECT_FLOAT_EQ(eml::length(l), 5.f);
    EXPECT_FLOAT_EQ(eml::length_sq(l), 25.f);
    EXPECT_TRUE (l == l);
    EXPECT_FALSE(l != l);

    eml::line2d l2{eml::vec2{0, 0}, eml::vec2{3, 4}};
    EXPECT_FLOAT_EQ(eml::length(l2), 5.f);
    EXPECT_TRUE(l2 == l2);
}//()


TEST(r4_shapes, ray)
{
    eml::ray r = eml::ray::create(eml::vec3{1, 0, 0}, eml::vec3{1, 0, 5});
    EXPECT_VEC3_NEAR(r.direction, (eml::vec3{0, 0, 1}), eps);
    EXPECT_VEC3_NEAR(eml::ray::end_point(r, 2.f), (eml::vec3{1, 0, 2}), eps);

    // rays from the center of the window go along the view direction
    eml::mat4 proj = eml::perspective(60.f, 1.f, 0.1f, 100.f);
    eml::vec3 eye{0, 0, 5};
    eml::mat4 view = eml::mat_lookat(eye, eml::vec3{0, 0, 0}, eml::vec3{0, 1, 0});

    eml::ray rv = eml::ray::create_from_view(proj, view, eye, eml::vec2{400, 400}, eml::vec2{800, 800});
    EXPECT_VEC3_NEAR(rv.direction, (eml::vec3{0, 0, -1}), eps);

    eml::ray ru = eml::ray::create_from_unproject_point(proj, view, eml::vec2{400, 400}, eml::vec2{800, 800}, eml::vec2{0, 0});
    EXPECT_VEC3_NEAR(ru.direction, (eml::vec3{0, 0, -1}), 1e-4f);
    EXPECT_VEC3_NEAR(ru.origin, (eml::vec3{0, 0, 4.9f}), 1e-4f);
}//()


TEST(r4_shapes, plane)
{
    eml::plane p = eml::plane::create(eml::vec3{0, 2, 0}, eml::vec3{0, 2, 1}, eml::vec3{1, 2, 0});
    EXPECT_VEC3_NEAR(p.normal, (eml::vec3{0, 1, 0}), eps);
    EXPECT_FLOAT_EQ(p.distance, 2.f);

    // test_point used + distance, create - distance
    EXPECT_FLOAT_EQ(eml::plane::test_point(p, eml::vec3{5, 2, 7}),  0.f);
    EXPECT_FLOAT_EQ(eml::plane::test_point(p, eml::vec3{0, 5, 0}),  3.f);
    EXPECT_FLOAT_EQ(eml::plane::test_point(p, eml::vec3{0, 0, 0}), -2.f);

    // three planes meet in one point (it called a function that does not exist)
    eml::plane px{eml::vec3{1, 0, 0}, 1.f};
    eml::plane py{eml::vec3{0, 1, 0}, 2.f};
    eml::plane pz{eml::vec3{0, 0, 1}, 3.f};
    EXPECT_VEC3_NEAR(eml::plane::overlap(px, py, pz), (eml::vec3{1, 2, 3}), eps);

    eml::plane copy = px;
    EXPECT_FLOAT_EQ(copy.distance, 1.f);
}//()


TEST(r4_shapes, sphere)
{
    eml::sphere s{eml::vec3{0, 0, 0}, 1.f};

    // grow used the square distance as the distance
    eml::sphere g = eml::sphere::grown(s, eml::vec3{3, 0, 0});
    EXPECT_FLOAT_EQ(g.radius, 2.f);
    EXPECT_VEC3_NEAR(g.position, (eml::vec3{1, 0, 0}), eps);

    // a point inside does not change the sphere
    eml::sphere h = eml::sphere::grown(s, eml::vec3{0.5f, 0, 0});
    EXPECT_FLOAT_EQ(h.radius, 1.f);

    eml::sphere::grow(s, eml::vec3{0, -5, 0});
    EXPECT_FLOAT_EQ(s.radius, 3.f);
    EXPECT_VEC3_NEAR(s.position, (eml::vec3{0, -2, 0}), eps);

    eml::sphere c = eml::sphere::create(eml::vec3{-1, -1, -1}, eml::vec3{1, 1, 1});
    EXPECT_VEC3_NEAR(c.position, (eml::vec3{0, 0, 0}), eps);
    EXPECT_FLOAT_EQ(c.radius, std::sqrt(3.f));

    eml::vec3 pts[] = {{-10, -1, 0}, {-5, -0.5f, 0}, {0, 0, 0}, {5, 0.5f, 0}, {10, 1, 0}};
    eml::sphere e = eml::sphere::create_from_eigen_vector(pts, 5, 50);
    EXPECT_VEC3_NEAR(e.position, (eml::vec3{0, 0, 0}), 1e-4f);
    EXPECT_NEAR(e.radius, eml::length(eml::vec3{10, 1, 0}), 1e-4f);
}//()


TEST(r4_shapes, triangle_barycentric)
{
    eml::triangle t{eml::vec3{0, 0, 0}, eml::vec3{1, 0, 0}, eml::vec3{0, 1, 0}};
    EXPECT_VEC3_NEAR(t[1], (eml::vec3{1, 0, 0}), 0.f);

    EXPECT_VEC3_NEAR(eml::barycentric_coordinates(t, t.a), (eml::vec3{1, 0, 0}), eps);
    EXPECT_VEC3_NEAR(eml::barycentric_coordinates(t, t.b), (eml::vec3{0, 1, 0}), eps);
    EXPECT_VEC3_NEAR(eml::barycentric_coordinates(t, t.c), (eml::vec3{0, 0, 1}), eps);
    EXPECT_VEC3_NEAR(eml::barycentric_coordinates(t, eml::vec3{0.25f, 0.25f, 0}), (eml::vec3{0.5f, 0.25f, 0.25f}), eps);

    eml::triangle2d t2{eml::vec2{0, 0}, eml::vec2{2, 0}, eml::vec2{0, 2}};
    EXPECT_VEC2_NEAR(eml::barycentric_coordinates(t2, eml::vec2{0.5f, 0.5f}), (eml::vec2{0.5f, 0.25f}), eps);
}//()


TEST(r4_shapes, aabb)
{
    eml::vec3 pts[] = {{1, -2, 3}, {-4, 5, 0}, {2, 0, -6}};
    eml::aabb a = eml::aabb::create(pts, 3);
    EXPECT_VEC3_NEAR(eml::aabb::min(a), (eml::vec3{-4, -2, -6}), eps);
    EXPECT_VEC3_NEAR(eml::aabb::max(a), (eml::vec3{ 2,  5,  3}), eps);

    float packed[] = {1, -2, 3,  -4, 5, 0,  2, 0, -6};
    EXPECT_TRUE(eml::aabb::create(packed, 9) == a);

    // == did not compile
    EXPECT_TRUE (a == a);
    EXPECT_FALSE(a != a);

    auto v = eml::aabb::get_vertices(eml::aabb{eml::vec3{0, 0, 0}, eml::vec3{1, 1, 1}});
    EXPECT_VEC3_NEAR(v[eml::aabb::down_left_backward], (eml::vec3{-1, -1, -1}), 0.f);
    EXPECT_VEC3_NEAR(v[eml::aabb::up_right_forward],   (eml::vec3{ 1,  1,  1}), 0.f);
}//()


TEST(r4_shapes, obb)
{
    // create was not static
    eml::aabb a{eml::vec3{1, 2, 3}, eml::vec3{1, 2, 3}};
    eml::obb o = eml::obb::create(a, eml::rotation_quat_z_deg(90.f));
    EXPECT_VEC3_NEAR(o.position, a.position, 0.f);
    EXPECT_VEC3_NEAR(o.orientation.x, (eml::vec3{0, 1, 0}), eps);
    EXPECT_VEC3_NEAR(o.orientation.y, (eml::vec3{-1, 0, 0}), eps);
    EXPECT_TRUE (o == o);
    EXPECT_FALSE(o != o);
}//()


TEST(r4_shapes, axis_projection)
{
    // the vertices of the obb were wrong (repeated, some missing)
    eml::obb o{eml::pivot{}, eml::vec3{0, 0, 0}, eml::vec3{1, 2, 3}};
    eml::axis_proj p = eml::axis_proj::interval(o, eml::vec3{0, 1, 0});
    EXPECT_FLOAT_EQ(p.min, -2.f);
    EXPECT_FLOAT_EQ(p.max,  2.f);
    p = eml::axis_proj::interval(o, eml::vec3{0, 0, 1});
    EXPECT_FLOAT_EQ(p.min, -3.f);

    eml::aabb a{eml::vec3{0, 0, 0}, eml::vec3{1, 1, 1}};
    p = eml::axis_proj::interval(a, eml::vec3{1, 1, 0});
    EXPECT_FLOAT_EQ(p.min, -2.f);
    EXPECT_FLOAT_EQ(p.max,  2.f);

    eml::triangle t{eml::vec3{0, 0, 0}, eml::vec3{2, 0, 0}, eml::vec3{0, 3, 0}};
    p = eml::axis_proj::interval(t, eml::vec3{0, 1, 0});
    EXPECT_FLOAT_EQ(p.min, 0.f);
    EXPECT_FLOAT_EQ(p.max, 3.f);

    eml::oriented_rectangle2d r{eml::vec2{0, 0}, eml::vec2{2, 1}, 90.f};
    eml::axis_proj2d p2 = eml::axis_proj2d::interval(r, eml::vec2{1, 0});
    EXPECT_NEAR(p2.min, -1.f, eps);
    EXPECT_NEAR(p2.max,  1.f, eps);
}//()


TEST(r4_shapes, pivot)
{
    eml::pivot a;
    eml::pivot b = a;
    EXPECT_TRUE (a == b);
    b.x = eml::vec3{0, 1, 0};
    EXPECT_TRUE (a != b);

    eml::pivot2d c;
    EXPECT_TRUE(c == c);
}//()


TEST(r4_shapes, frustum)
{
    eml::mat4 proj = eml::perspective(90.f, 1.f, 1.f, 10.f);
    eml::mat4 view = eml_test::identity();

    // planes extracted with the wrong rows, normalization added 1/|n| to the distance
    eml::frustum f = eml::frustum::create(proj * view);

    // near plane: z = -1, far plane: z = -10, normals inside
    EXPECT_VEC3_NEAR(f.near().normal, (eml::vec3{0, 0, -1}), eps);
    EXPECT_NEAR(f.near().distance, 1.f, eps);
    EXPECT_VEC3_NEAR(f.far().normal, (eml::vec3{0, 0, 1}), eps);
    EXPECT_NEAR(f.far().distance, -10.f, 1e-4f);

    // corners of the near plane: 90 degrees -> x and y in [-1, 1]
    eml::frustum::points c = f.get_points();
    EXPECT_VEC3_NEAR(c[0], (eml::vec3{-1, 1, -1}), 1e-4f);
    EXPECT_VEC3_NEAR(c[7], (eml::vec3{10, -10, -10}), 1e-3f);
}//()


TEST(r2_shapes, circle_bound)
{
    // the centroid was divided at every iteration
    eml::vec2 pts[] = {{-1, 0}, {1, 0}, {0, 3}, {0, -3}};
    eml::circle2d c = eml::circle2d::bound(pts, 4);
    EXPECT_VEC2_NEAR(c.position, (eml::vec2{0, 0}), eps);
    EXPECT_FLOAT_EQ(c.radius, 3.f);

    float packed[] = {-1, 0,  1, 0,  0, 3,  0, -3};
    eml::circle2d c2 = eml::circle2d::bound(packed, 8);
    EXPECT_VEC2_NEAR(c2.position, (eml::vec2{0, 0}), eps);
    EXPECT_FLOAT_EQ(c2.radius, 3.f);
}//()


TEST(r2_shapes, rectangle)
{
    eml::rectangle2d r = eml::rectangle2d::create(eml::vec2{-1, -2}, eml::vec2{3, 4});
    EXPECT_VEC2_NEAR(r.origin, (eml::vec2{1, 1}), eps);
    EXPECT_VEC2_NEAR(r.size,   (eml::vec2{4, 6}), eps);
    EXPECT_VEC2_NEAR(eml::rectangle2d::min(r), (eml::vec2{-1, -2}), eps);
    EXPECT_VEC2_NEAR(eml::rectangle2d::max(r), (eml::vec2{ 3,  4}), eps);

    // bound from packed values had no return
    float packed[] = {-1, 4,  3, -2,  0, 0};
    eml::rectangle2d b = eml::rectangle2d::bound(packed, 6);
    EXPECT_VEC2_NEAR(eml::rectangle2d::min(b), (eml::vec2{-1, -2}), eps);
    EXPECT_VEC2_NEAR(eml::rectangle2d::max(b), (eml::vec2{ 3,  4}), eps);

    eml::vec2 pts[] = {{-1, 4}, {3, -2}, {0, 0}};
    eml::rectangle2d b2 = eml::rectangle2d::bound(pts, 3);
    EXPECT_VEC2_NEAR(b2.size, (eml::vec2{4, 6}), eps);

    // 3d: bound had an infinite loop and took vec2 points
    float packed3[] = {0, 0, 0,  2, 4, 6};
    eml::rectangle r3 = eml::rectangle::bound(packed3, 6);
    EXPECT_VEC3_NEAR(r3.origin, (eml::vec3{1, 2, 3}), eps);
    EXPECT_VEC3_NEAR(r3.size,   (eml::vec3{2, 4, 6}), eps);

    eml::vec3 pts3[] = {{0, 0, 0}, {2, 4, 6}};
    EXPECT_VEC3_NEAR(eml::rectangle::bound(pts3, 2).size, (eml::vec3{2, 4, 6}), eps);

    // the copy constructor was explicit
    eml::oriented_rectangle2d o{eml::vec2{1, 1}, eml::vec2{1, 2}, 30.f};
    eml::oriented_rectangle2d o2 = o;
    EXPECT_FLOAT_EQ(o2.rotation, 30.f);
}//()
