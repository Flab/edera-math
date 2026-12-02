//
// vec.h
//

#include "test_utils.h"

using eml_test::eps;


TEST(r4_vec, init)
{
    eml::vec2 v2{1.f, 2.f};
    EXPECT_EQ(1.f, v2.x);
    EXPECT_EQ(2.f, v2.y);

    eml::vec3 v3{1.f, 2.f, 3.f};
    EXPECT_EQ(1.f, v3.x);
    EXPECT_EQ(2.f, v3.y);
    EXPECT_EQ(3.f, v3.z);

    eml::vec4 v4{1.f, 2.f, 3.f, 4.f};
    EXPECT_EQ(1.f, v4.x);
    EXPECT_EQ(2.f, v4.y);
    EXPECT_EQ(3.f, v4.z);
    EXPECT_EQ(4.f, v4.w);
}//()


TEST(r4_vec, compare)
{
    eml::ivec2 c2 = eml::compare(eml::vec2{32.f, 45.f}, eml::vec2{12.f, 45.f});
    EXPECT_EQ( 0, c2.x);
    EXPECT_EQ(-1, c2.y);

    eml::ivec3 c3 = eml::compare(eml::vec3{12.65f, 32.43f, 12.43f}, eml::vec3{12.65f, 45.56f, 12.43f});
    EXPECT_EQ(-1, c3.x);
    EXPECT_EQ( 0, c3.y);
    EXPECT_EQ(-1, c3.z);

    eml::ivec4 c4 = eml::compare(eml::vec4{12.65f, 32.43f, 12.43f, 54.065f}, eml::vec4{12.65f, 45.56f, 12.43f, 0.432f});
    EXPECT_EQ(-1, c4.x);
    EXPECT_EQ( 0, c4.y);
    EXPECT_EQ(-1, c4.z);
    EXPECT_EQ( 0, c4.w);

    // with double the comparison gives a mask of long: it did not compile
    eml::ivec3 cd = eml::compare(eml::vec3_t<double>{1, 2, 3}, eml::vec3_t<double>{1, 0, 3});
    EXPECT_EQ(-1, cd.x);
    EXPECT_EQ( 0, cd.y);
    EXPECT_TRUE (eml::isequal(eml::vec4_t<double>{1, 2, 3, 4}, eml::vec4_t<double>{1, 2, 3, 4}));
    EXPECT_TRUE (eml::almost_equal(eml::vec2_t<double>{1, 2}, eml::vec2_t<double>{1, 2.0000001}));
    EXPECT_FALSE(eml::almost_equal(eml::vec2_t<double>{1, 2}, eml::vec2_t<double>{1, 2.1}));
}//()


TEST(r4_vec, isequal_almost_equal)
{
    EXPECT_TRUE (eml::isequal(eml::vec2{1.65f, 2.43f}, eml::vec2{1.65f, 2.43f}));
    EXPECT_FALSE(eml::isequal(eml::vec2{6.54f, 93.724f}, eml::vec2{1.65f, 2.43f}));

    EXPECT_TRUE (eml::isequal(eml::vec3{1.65f, 2.43f, 40.32f}, eml::vec3{1.65f, 2.43f, 40.32f}));
    EXPECT_FALSE(eml::isequal(eml::vec3{6.54f, 93.724f, 25.53f}, eml::vec3{1.65f, 2.43f, 40.32f}));

    EXPECT_TRUE (eml::isequal(eml::vec4{1.65f, 2.43f, 40.32f, 54.f}, eml::vec4{1.65f, 2.43f, 40.32f, 54.f}));
    EXPECT_FALSE(eml::isequal(eml::vec4{6.54f, 93.724f, 25.53f, 43.f}, eml::vec4{1.65f, 2.43f, 40.32f, 54.f}));

    EXPECT_TRUE (eml::almost_equal(eml::vec3{1.f, 2.f, 3.f}, eml::vec3{1.f, 2.f, 3.0000001f}));
    EXPECT_FALSE(eml::almost_equal(eml::vec3{1.f, 2.f, 3.f}, eml::vec3{1.f, 2.f, 3.1f}));
    EXPECT_TRUE (eml::almost_equal(eml::vec3{1.f, 2.f, 3.f}, eml::vec3{1.f, 2.f, 3.1f}, 0.2f));
}//()


TEST(r4_vec, abs)
{
    EXPECT_TRUE(eml::isequal(eml::abs(eml::vec2{-1.f, 2.f}), eml::vec2{1.f, 2.f}));
    EXPECT_TRUE(eml::isequal(eml::abs(eml::vec3{-1.f, 2.f, -3.f}), eml::vec3{1.f, 2.f, 3.f}));
    EXPECT_TRUE(eml::isequal(eml::abs(eml::vec4{-1.f, 2.f, -3.f, -4.f}), eml::vec4{1.f, 2.f, 3.f, 4.f}));
}//()


TEST(r4_vec, dot)
{
    EXPECT_FLOAT_EQ(eml::dot(eml::vec2{32.f, 43.32f}, eml::vec2{54.2f, 26.75f}), 2893.21f);
    EXPECT_FLOAT_EQ(eml::dot(eml::vec3{32.f, 43.32f, 12.32f}, eml::vec3{54.2f, 26.75f, 6.65f}), 2975.138f);
    EXPECT_FLOAT_EQ(eml::dot(eml::vec4{32.f, 43.32f, 12.32f, 76.f}, eml::vec4{54.2f, 26.75f, 6.65f, 123.22f}), 12339.858f);
}//()


TEST(r4_vec, cross)
{
    EXPECT_VEC3_NEAR(eml::cross(eml::vec3{1, 0, 0}, eml::vec3{0, 1, 0}), (eml::vec3{0, 0, 1}), eps);

    eml::vec3 c = eml::cross(eml::vec3{32.f, 43.32f, 12.32f}, eml::vec3{54.2f, 26.75f, 6.65f});
    EXPECT_NEAR(c.x,   -41.482f, 1e-3f);
    EXPECT_NEAR(c.y,   454.944f, 1e-3f);
    EXPECT_NEAR(c.z, -1491.944f, 1e-3f);
}//()


TEST(r4_vec, length_distance)
{
    EXPECT_FLOAT_EQ(eml::length_sq(eml::vec2{3.f, 4.f}), 25.f);
    EXPECT_FLOAT_EQ(eml::length(eml::vec2{3.f, 4.f}), 5.f);
    EXPECT_FLOAT_EQ(eml::length(eml::vec3{2.f, 3.f, 6.f}), 7.f);
    EXPECT_FLOAT_EQ(eml::length(eml::vec4{1.f, 1.f, 1.f, 1.f}), 2.f);

    EXPECT_FLOAT_EQ(eml::distance_sq(eml::vec3{1.f, 1.f, 1.f}, eml::vec3{3.f, 4.f, 7.f}), 49.f);
    EXPECT_FLOAT_EQ(eml::distance(eml::vec3{1.f, 1.f, 1.f}, eml::vec3{3.f, 4.f, 7.f}), 7.f);
    EXPECT_FLOAT_EQ(eml::distance(eml::vec2{0.f, 0.f}, eml::vec2{3.f, 4.f}), 5.f);
}//()


TEST(r4_vec, normalize)
{
    EXPECT_TRUE(eml::almost_equal(eml::normalize(eml::vec2{32.f,  43.32f}),  eml::vec2{0.594161f, 0.804346f}));
    EXPECT_TRUE(eml::almost_equal(eml::normalize(eml::vec3{32.f,  43.32f, 12.32f}),  eml::vec3{0.579201f, 0.784093f, 0.222992f}));
    EXPECT_TRUE(eml::almost_equal(eml::normalize(eml::vec4{32.f,  43.32f, 12.32f, 76.f}),  eml::vec4{0.340572f, 0.461049f, 0.131120f, 0.808858f}));
}//()


TEST(r4_vec, triple_product)
{
    EXPECT_FLOAT_EQ(eml::triple_product(eml::vec3{1, 0, 0}, eml::vec3{0, 1, 0}, eml::vec3{0, 0, 1}), 1.f);
    EXPECT_FLOAT_EQ(eml::triple_product(eml::vec4{1, 0, 0, 9}, eml::vec4{0, 1, 0, 9}, eml::vec4{0, 0, 2, 9}), 2.f);
}//()


TEST(r4_vec, angle_between)
{
    EXPECT_NEAR(eml::angle_between_deg(eml::vec3{1, 0, 0}, eml::vec3{0, 1, 0}), 90.f, 1e-4f);
    EXPECT_NEAR(eml::angle_between_rad(eml::vec2{1, 0}, eml::vec2{-1, 0}), eml::kns::pi<float>, 1e-4f);
    // parallel vectors: the cosine can be slightly > 1, it must not give NaN
    EXPECT_FALSE(std::isnan(eml::angle_between_rad(eml::vec3{0.3f, 0.7f, 0.1f}, eml::vec3{0.3f, 0.7f, 0.1f})));
}//()


TEST(r4_vec, projection_perpendicular_reflection)
{
    eml::vec3 a{2, 3, 0};
    eml::vec3 b{1, 0, 0};
    EXPECT_VEC3_NEAR(eml::projection(a, b), (eml::vec3{2, 0, 0}), eps);
    EXPECT_VEC3_NEAR(eml::perpendicular(a, b), (eml::vec3{0, 3, 0}), eps);
    EXPECT_VEC3_NEAR(eml::reflection(eml::vec3{1, -1, 0}, eml::vec3{0, 1, 0}), (eml::vec3{1, 1, 0}), eps);
    EXPECT_VEC2_NEAR(eml::projection(eml::vec2{2, 3}, eml::vec2{0, 2}), (eml::vec2{0, 3}), eps);
}//()


TEST(r4_vec, centroid)
{
    eml::vec3 pts[] = {{0, 0, 0}, {2, 0, 0}, {0, 4, 0}, {2, 4, 8}};
    EXPECT_VEC3_NEAR(eml::centroid(pts, 4), (eml::vec3{1, 2, 2}), eps);

    eml::vec2 pts2[] = {{0, 0}, {4, 2}};
    EXPECT_VEC2_NEAR(eml::centroid(pts2, 2), (eml::vec2{2, 1}), eps);
}//()


TEST(r4_vec, extreme_points)
{
    eml::vec3 pts[] = {{1, -2, 3}, {-4, 5, 0}, {2, 0, -6}};
    eml::vec3 min, max;
    eml::extreme_points(pts, 3, min, max);
    EXPECT_VEC3_NEAR(min, (eml::vec3{-4, -2, -6}), eps);
    EXPECT_VEC3_NEAR(max, (eml::vec3{ 2,  5,  3}), eps);

    float packed[] = {1, -2, 3,  -4, 5, 0,  2, 0, -6};
    eml::extreme_points(packed, 9, min, max);
    EXPECT_VEC3_NEAR(min, (eml::vec3{-4, -2, -6}), eps);
    EXPECT_VEC3_NEAR(max, (eml::vec3{ 2,  5,  3}), eps);

    eml::vec2 pts2[] = {{1, -2}, {-4, 5}};
    eml::vec2 min2, max2;
    eml::extreme_points(pts2, 2, min2, max2);
    EXPECT_VEC2_NEAR(min2, (eml::vec2{-4, -2}), eps);
    EXPECT_VEC2_NEAR(max2, (eml::vec2{ 1,  5}), eps);
}//()


TEST(r4_vec, extreme_points_along_direction)
{
    eml::vec3 pts[] = {{1, 0, 0}, {-3, 1, 0}, {5, -1, 0}, {0, 9, 0}};
    eml::vec3 min, max;
    eml::extreme_points_along_direction(pts, 4, eml::vec3{1, 0, 0}, min, max);
    EXPECT_VEC3_NEAR(min, pts[1], eps);
    EXPECT_VEC3_NEAR(max, pts[2], eps);

    eml::extreme_points_along_direction(pts, 4, eml::vec3{0, 1, 0}, min, max);
    EXPECT_VEC3_NEAR(min, pts[2], eps);
    EXPECT_VEC3_NEAR(max, pts[3], eps);
}//()


TEST(r4_vec, cross_sat)
{
    // not parallel: the cross product
    EXPECT_VEC3_NEAR(eml::cross_sat(eml::vec3{1, 0, 0}, eml::vec3{0, 1, 0}), (eml::vec3{0, 0, 1}), eps);
    // parallel: zero
    EXPECT_VEC3_NEAR(eml::cross_sat(eml::vec3{1, 0, 0}, eml::vec3{2, 0, 0}), (eml::vec3{0, 0, 0}), eps);

    // parallel edges: an axis perpendicular to the edge in the plane of the two edges
    eml::vec3 ax = eml::cross_sat(eml::vec3{0, 0, 0}, eml::vec3{1, 0, 0}, eml::vec3{0, 1, 0}, eml::vec3{1, 1, 0});
    EXPECT_NEAR(eml::dot(ax, eml::vec3{1, 0, 0}), 0.f, eps);
    EXPECT_GT(eml::length(ax), 0.f);
}//()


TEST(r4_vec, spherical_coordinates)
{
    // it returned nothing (undefined behavior)
    EXPECT_VEC3_NEAR(eml::spherical_coordinates_rad(0.f, 0.f, 2.f), (eml::vec3{0, 0, 2}), eps);
    EXPECT_VEC3_NEAR(eml::spherical_coordinates_deg(90.f, 0.f, 1.f), (eml::vec3{-1, 0, 0}), eps);
    EXPECT_NEAR(eml::length(eml::spherical_coordinates_deg(33.f, 71.f, 3.f)), 3.f, eps);
}//()
