//
// intersections_2d.h
//

#include "test_utils.h"

namespace {
    // center (0, 0), size 2: from -1 to 1
    const eml::rectangle2d unit_rect{eml::vec2{0, 0}, eml::vec2{2, 2}};
}


TEST(intersections_2d, point_line)
{
    // it used p2, that does not exist, and divided by zero with vertical lines
    eml::line2d l{eml::vec2{0, 0}, eml::vec2{4, 2}};
    EXPECT_TRUE (eml::intersection(eml::vec2{2, 1}, l));
    EXPECT_TRUE (eml::intersection(l, eml::vec2{0, 0}));
    EXPECT_FALSE(eml::intersection(eml::vec2{2, 1.5f}, l));
    EXPECT_FALSE(eml::intersection(eml::vec2{6, 3}, l));       // on the line, outside the segment

    eml::line2d vertical{eml::vec2{1, 0}, eml::vec2{1, 5}};
    EXPECT_TRUE (eml::intersection(eml::vec2{1, 3}, vertical));
    EXPECT_FALSE(eml::intersection(eml::vec2{2, 3}, vertical));
}//()


TEST(intersections_2d, point_rectangle)
{
    EXPECT_TRUE (eml::intersection(eml::vec2{0.5f, -0.5f}, unit_rect));
    EXPECT_FALSE(eml::intersection(unit_rect, eml::vec2{1.5f, 0}));

    // oriented: the rectangle was moved by half its size
    eml::oriented_rectangle2d o{eml::vec2{5, 5}, eml::vec2{2, 0.5f}, 90.f};
    EXPECT_TRUE (eml::intersection(eml::vec2{5, 6.5f}, o));
    EXPECT_FALSE(eml::intersection(o, eml::vec2{6.5f, 5}));
}//()


TEST(intersections_2d, point_circle)
{
    eml::circle2d c{eml::vec2{1, 1}, 1.f};
    EXPECT_TRUE (eml::intersection(eml::vec2{1.5f, 1}, c));
    EXPECT_FALSE(eml::intersection(c, eml::vec2{3, 1}));
}//()


TEST(intersections_2d, line_circle)
{
    // the circle position was not subtracted, the segment ends were not handled
    eml::circle2d c{eml::vec2{5, 5}, 1.f};
    EXPECT_TRUE (eml::intersection(eml::line2d{eml::vec2{0, 5}, eml::vec2{10, 5}}, c));
    EXPECT_FALSE(eml::intersection(c, eml::line2d{eml::vec2{0, 7}, eml::vec2{10, 7}}));
    EXPECT_TRUE (eml::intersection(eml::line2d{eml::vec2{0, 5}, eml::vec2{4.5f, 5}}, c));    // ends inside
    EXPECT_FALSE(eml::intersection(eml::line2d{eml::vec2{0, 5}, eml::vec2{3, 5}}, c));
}//()


TEST(intersections_2d, line_rectangle)
{
    // the direction was computed with an assignment
    EXPECT_TRUE (eml::intersection(eml::line2d{eml::vec2{-5, 0}, eml::vec2{5, 0}}, unit_rect));
    EXPECT_TRUE (eml::intersection(unit_rect, eml::line2d{eml::vec2{-5, -5}, eml::vec2{5, 5}}));
    EXPECT_FALSE(eml::intersection(eml::line2d{eml::vec2{-5, 3}, eml::vec2{5, 3}}, unit_rect));
    EXPECT_FALSE(eml::intersection(eml::line2d{eml::vec2{-5, 0}, eml::vec2{-3, 0}}, unit_rect));
    // horizontal and vertical lines made the slab range invalid
    EXPECT_TRUE (eml::intersection(eml::line2d{eml::vec2{0, -5}, eml::vec2{0, 5}}, unit_rect));
    EXPECT_FALSE(eml::intersection(eml::line2d{eml::vec2{3, -5}, eml::vec2{3, 5}}, unit_rect));
    EXPECT_FALSE(eml::intersection(eml::line2d{eml::vec2{-5, -5}, eml::vec2{-2, -2}}, unit_rect)); // stops before
    EXPECT_FALSE(eml::intersection(eml::line2d{eml::vec2{0, 3}, eml::vec2{3, 0}}, unit_rect));     // passes near the corner

    eml::oriented_rectangle2d o{eml::vec2{0, 0}, eml::vec2{3, 0.5f}, 90.f};
    EXPECT_TRUE (eml::intersection(eml::line2d{eml::vec2{-5, 2}, eml::vec2{5, 2}}, o));
    EXPECT_FALSE(eml::intersection(o, eml::line2d{eml::vec2{-5, 4}, eml::vec2{5, 4}}));
}//()


TEST(intersections_2d, circle_shapes)
{
    eml::circle2d a{eml::vec2{0, 0}, 1.f};
    EXPECT_TRUE (eml::intersection(a, eml::circle2d{eml::vec2{1.5f, 0}, 1.f}));
    EXPECT_FALSE(eml::intersection(a, eml::circle2d{eml::vec2{2.5f, 0}, 1.f}));

    EXPECT_TRUE (eml::intersection(eml::circle2d{eml::vec2{1.5f, 0}, 1.f}, unit_rect));
    EXPECT_FALSE(eml::intersection(unit_rect, eml::circle2d{eml::vec2{2, 2}, 1.f}));

    eml::oriented_rectangle2d o{eml::vec2{0, 0}, eml::vec2{3, 0.5f}, 90.f};
    EXPECT_TRUE (eml::intersection(eml::circle2d{eml::vec2{0, 3.5f}, 1.f}, o));
    EXPECT_FALSE(eml::intersection(o, eml::circle2d{eml::vec2{3, 0}, 1.f}));
}//()


TEST(intersections_2d, rectangles)
{
    EXPECT_TRUE (eml::intersection(unit_rect, eml::rectangle2d{eml::vec2{1.5f, 0}, eml::vec2{2, 2}}));
    EXPECT_FALSE(eml::intersection(unit_rect, eml::rectangle2d{eml::vec2{3, 0}, eml::vec2{2, 2}}));
    EXPECT_TRUE (eml::intersection_sat(unit_rect, eml::rectangle2d{eml::vec2{1.5f, 0}, eml::vec2{2, 2}}));
    EXPECT_FALSE(eml::intersection_sat(unit_rect, eml::rectangle2d{eml::vec2{3, 0}, eml::vec2{2, 2}}));

    // rectangle - oriented rectangle: wrong axis and missing interval function
    eml::oriented_rectangle2d diamond{eml::vec2{2.3f, 0}, eml::vec2{1, 1}, 45.f};
    EXPECT_TRUE (eml::intersection(unit_rect, diamond));
    eml::oriented_rectangle2d far{eml::vec2{2.5f, 0}, eml::vec2{1, 1}, 45.f};
    EXPECT_FALSE(eml::intersection(far, unit_rect));

    // oriented - oriented
    eml::oriented_rectangle2d a{eml::vec2{0, 0}, eml::vec2{1, 1}, 45.f};
    EXPECT_TRUE (eml::intersection(a, diamond));
    eml::oriented_rectangle2d b{eml::vec2{2.9f, 0}, eml::vec2{1, 1}, 45.f};
    EXPECT_FALSE(eml::intersection(a, b));
    eml::oriented_rectangle2d c{eml::vec2{0, 3}, eml::vec2{3, 0.5f}, 90.f};
    EXPECT_TRUE (eml::intersection(c, eml::oriented_rectangle2d{eml::vec2{0, 5.5f}, eml::vec2{1, 1}, 0.f}));
}//()
