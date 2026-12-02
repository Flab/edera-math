/**
     @file eml/eml.h
     @author Fabio Gagliardi <fga.gagliardi@gmail.com>
     @version 1.0

     @section LICENSE

     The MIT License (MIT)

    Permission is hereby granted, free of charge, to any person
    obtaining a copy of this software and associated documentation
    files (the "Software"), to deal in the Software without
    restriction, including without limitation the rights to use,
    copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following
    conditions:

    The above copyright notice and this permission notice shall be
    included in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
    EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
    OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
    NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
    HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
    WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
    OTHER DEALINGS IN THE SOFTWARE.
*/


#ifndef EDERA_MATH_EML_H
#define EDERA_MATH_EML_H

#include "eml/geom/r4/r4_types.h"
#include "eml/geom/r4/vec.h"
#include "eml/geom/r4/quat.h"
#include "eml/geom/r4/mat.h"
#include "eml/geom/r4/dual_quat.h"
#include "eml/geom/r4/transform.h"

#include "eml/geom/r4/points.h"


#include "eml/geom/r4/circle.h"
#include "eml/geom/r4/rectangle.h"

#include "eml/geom/r4/line.h"
#include "eml/geom/r4/ray.h"
#include "eml/geom/r4/pivot.h"
#include "eml/geom/r4/axis.h"

#include "eml/geom/r4/triangle.h"
#include "eml/geom/r4/sphere.h"
#include "eml/geom/r4/plane.h"
#include "eml/geom/r4/bounding_boxes.h"
#include "eml/geom/r4/frustum.h"

#include "eml/geom/r4/intersections_2d.h"
#include "eml/geom/r4/intersections_3d.h"

#include "eml/geom/r4/curves.h"
#include "eml/geom/r4/interpolation.h"

#include "eml/geom/rn/n_vec.h"
#include "eml/stat/common_stat.h"


/**
 @brief Basic types
 @author <fga.gagliardi@gmail.com>
*/


namespace eml{

    using vec4 = vec4_t<float>;
    using vec3 = vec3_t<float>;
    using vec2 = vec2_t<float>;

    using ivec4= vec4_t<int>;
    using ivec3 = vec3_t<int>;
    using ivec2 = vec2_t<int>;

    using mat2 = mat2_t<float>;
    using mat3 = mat3_t<float>;
    using mat4 = mat4_t<float>;

    using transform = transform_t<float>;

    using quat      = quat_t<float>;
    using dual_quat = dual_quat_t<float>;

    template<uint32_t N> using points = points_t<float, N>;

    using circle2d    = circle2d_t<float>;
    using triangle2d  = triangle2d_t<float>;
    using rectangle2d = rectangle2d_t<float>;
    using oriented_rectangle2d = oriented_rectangle2d_t<float>;
    using pivot2d     = pivot2d_t<float>;
    using axis_proj2d = axis_proj2d_t<float>;

    using line2d  = line2d_t<float>;
    using line    = line_t<float>;
    using ray     = ray_t<float>;

    using pivot     = pivot_t<float>;
    using axis_proj = axis_proj_t<float>;
    using ap_axis   = ap_axis_t<float>;
    using triangle  = triangle_t<float>;
    using sphere    = sphere_t<float>;
    using plane     = plane_t<float>;
    using aabb      = aabb_t<float>;
    using obb       = obb_t<float>;
    using rectangle = rectangle_t<float>;
    using frustum   = frustum_t<float>;

}//{}

#endif //EDERA_MATH_EML_H
