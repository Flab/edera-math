//
// Created by Fabio Gagliardi on 3/22/2017.
//

#ifndef EDERA_MATH_INTERSECTIONS_2D_H
#define EDERA_MATH_INTERSECTIONS_2D_H

#include "rectangle.h"
#include "circle.h"
#include "line.h"
#include "axis.h"
#include "mat.h"

namespace eml{


//======================================================================================================================
//----HELPERS
//======================================================================================================================

    // the point _p in the local space of the oriented rectangle (center in the origin, axis aligned)
    template<typename T> constexpr vec2_t<T> to_local(const oriented_rectangle2d_t<T> &_or, vec2_t<T> _p)
    {
        return mat2d_rotation_deg(-_or.rotation) * (_p - _or.position);
    }//()

    // the oriented rectangle without rotation, centered in the origin
    template<typename T> constexpr rectangle2d_t<T> local_rectangle(const oriented_rectangle2d_t<T> &_or)
    {
        return rectangle2d_t<T>{vec2_t<T>{T(0), T(0)}, _or.halfext * T(2)};
    }//()




//======================================================================================================================
//----SEPARATING AXIS THEOREM
//======================================================================================================================

    //----[RECTANGLE - RECTANGLE PROJECTION TEST]
    template<typename T> constexpr bool proj_overlap(const rectangle2d_t<T> &_a, const rectangle2d_t<T> &_b, const vec2_t<T> &_axis)
    {
        axis_proj2d_t<T> a = axis_proj2d_t<T>::interval(_a, _axis);
        axis_proj2d_t<T> b = axis_proj2d_t<T>::interval(_b, _axis);
        return eml::islessequal(b.min, a.max) && eml::islessequal(a.min, b.max);
    }//()

    //----[RECTANGLE - ORIENTED RECTANGLE PROJECTION TEST]
    template<typename T> constexpr bool proj_overlap(const rectangle2d_t<T> &_a, const oriented_rectangle2d_t<T> &_b, vec2_t<T> _axis)
    {
        axis_proj2d_t<T> a = axis_proj2d_t<T>::interval(_a, _axis);
        axis_proj2d_t<T> b = axis_proj2d_t<T>::interval(_b, _axis);
        return eml::islessequal(b.min, a.max) && eml::islessequal(a.min, b.max);
    }//()


    //----[RECTANGLE - RECTANGLE SAT]
    template<typename T> constexpr bool intersection_sat(const rectangle2d_t<T> &_a, const rectangle2d_t<T> &_b)
    {
        vec2_t<T> axis[] = {vec2_t<T>{1, 0}, vec2_t<T>{0, 1}};
        for (uint32_t i = 0; i < 2; ++i) {
            if (!proj_overlap(_a, _b, axis[i]))
                return false;
        }//-
        return true;
    }//()


    //----[RECTANGLE - ORIENTED RECTANGLE SAT]
    template<typename T> constexpr bool intersection_sat(const rectangle2d_t<T> &_a, const  oriented_rectangle2d_t<T> &_b)
    {
        mat2_t<T> rot = mat2d_rotation_deg(_b.rotation);

        vec2_t<T> axisTest[] = {vec2_t<T>{1, 0},
                                vec2_t<T>{0, 1},
                                rot * vec2_t<T>{1, 0},
                                rot * vec2_t<T>{0, 1}};

        for (uint32_t i = 0; i < 4; ++i) {
            if (!proj_overlap(_a, _b, axisTest[i]))
                return false;
        }//-
        return true;
    }//()




//======================================================================================================================
//----POINT and LINE
//======================================================================================================================

    template<typename T> constexpr bool intersection(vec2_t<T> _p, const line2d_t<T> &_l)
    {
        vec2_t<T> d  = _l.p1 - _l.p0;
        vec2_t<T> dp = _p - _l.p0;

        // collinear
        T crs = d.x * dp.y - d.y * dp.x;
        T tolerance = T(0.000001) * eml::max(T(1), length_sq(d));
        if (eml::isgreater(eml::abs(crs), tolerance))
            return false;

        // inside the segment
        T t = dot(dp, d);
        return eml::isgreaterequal(t, T(0)) && eml::islessequal(t, length_sq(d));
    }//()

    template<typename T> constexpr bool intersection(const line2d_t<T> &_l, vec2_t<T> _p)
    {
        return intersection(_p, _l);
    }//()




//======================================================================================================================
//----POINT and RECTANGLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(vec2_t<T> _p, const rectangle2d_t<T> &_r)
    {
        vec2_t<T> min = rectangle2d_t<T>::min(_r);
        vec2_t<T> max = rectangle2d_t<T>::max(_r);

        return eml::islessequal(min.x, _p.x) &&
               eml::islessequal(min.y, _p.y) &&
               eml::isgreaterequal(max.x, _p.x) &&
               eml::isgreaterequal(max.y, _p.y);
    }//()

    template<typename T> constexpr bool intersection(vec2_t<T> _p, const oriented_rectangle2d_t<T> &_or)
    {
        return intersection(to_local(_or, _p), local_rectangle(_or));
    }//()


    template<typename T> constexpr bool intersection(const rectangle2d_t<T> &_r, vec2_t<T> _p)
    {
        return intersection(_p, _r);
    }//()

    template<typename T> constexpr bool intersection(const oriented_rectangle2d_t<T> &_or, vec2_t<T> _p)
    {
        return intersection(_p, _or);
    }//()




//======================================================================================================================
//----POINT and CIRCLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(vec2_t<T> _p, const circle2d_t<T>&_c)
    {
        T r2 = _c.radius * _c.radius;
        return eml::islessequal(distance_sq(_p, _c.position), r2);
    }//()

    template<typename T> constexpr bool intersection(const circle2d_t<T>&_c, vec2_t<T> _p)
    {
        return intersection(_p, _c);
    }//()




//======================================================================================================================
//----LINE and CIRCLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(const line2d_t<T>&_l, const circle2d_t<T>&_c)
    {
        vec2_t<T> dir = _l.p1 - _l.p0;
        T t = dot(_c.position - _l.p0, dir) / dot(dir, dir);
        t = eml::clamp(t, T(0), T(1));

        vec2_t<T> closest = _l.p0 + dir * t;
        T r2 = _c.radius * _c.radius;
        return eml::islessequal(length_sq(closest - _c.position), r2);
    }//()

    template<typename T> constexpr bool intersection(const circle2d_t<T>&_c, const line2d_t<T>&_l)
    {
        return intersection(_l, _c);
    }//()




//======================================================================================================================
//----LINE and RECTANGLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(const line2d_t<T>&_l, const rectangle2d_t<T> &_r)
    {
        if (intersection(_l.p0, _r) || intersection(_l.p1, _r))
            return true;

        // slab method with t in [0, 1] along the segment
        vec2_t<T> d = _l.p1 - _l.p0;
        vec2_t<T> rmin = rectangle2d_t<T>::min(_r);
        vec2_t<T> rmax = rectangle2d_t<T>::max(_r);

        T tmin = T(0);
        T tmax = T(1);

        for (int i = 0; i < 2; ++i) {
            if (eml::isequal(d[i], T(0))) {
                // parallel to this axis: it must already be inside the slab
                if (eml::isless(_l.p0[i], rmin[i]) || eml::isgreater(_l.p0[i], rmax[i]))
                    return false;
                continue;
            }
            T t1 = (rmin[i] - _l.p0[i]) / d[i];
            T t2 = (rmax[i] - _l.p0[i]) / d[i];
            tmin = eml::max(tmin, eml::min(t1, t2));
            tmax = eml::min(tmax, eml::max(t1, t2));
            if (eml::isgreater(tmin, tmax))
                return false;
        }
        return true;
    }//()

    template<typename T> constexpr bool intersection(const rectangle2d_t<T> &_r, const line2d_t<T>&_l)
    {
        return intersection(_l, _r);
    }//()




//======================================================================================================================
//----LINE and ORIENTED RECTANGLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(const line2d_t<T>&_l, const oriented_rectangle2d_t<T> &_or)
    {
        line2d_t<T> line{to_local(_or, _l.p0), to_local(_or, _l.p1)};
        return intersection(line, local_rectangle(_or));
    }//()

    template<typename T> constexpr bool intersection(const oriented_rectangle2d_t<T> &_or, const line2d_t<T>&_l)
    {
        return intersection(_l, _or);
    }//()




//======================================================================================================================
//----CIRCLE and CIRCLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(const circle2d_t<T>&_a, const circle2d_t<T>&_b)
    {
        T r = _a.radius + _b.radius;
        T r2 = r * r;
        return eml::islessequal(length_sq(_b.position - _a.position), r2);
    }//()




//======================================================================================================================
//----CIRCLE and RECTANGLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(const circle2d_t<T>&_c, const rectangle2d_t<T> &_r)
    {
        vec2_t<T> min = rectangle2d_t<T>::min(_r);
        vec2_t<T> max = rectangle2d_t<T>::max(_r);

        vec2_t<T> closest{
                eml::clamp(_c.position.x, min.x, max.x),
                eml::clamp(_c.position.y, min.y, max.y)
        };//<

        return eml::islessequal(length_sq(closest - _c.position), _c.radius * _c.radius);
    }//()

    template<typename T> constexpr bool intersection(const rectangle2d_t<T> &_r, const circle2d_t<T>&_c)
    {
        return intersection(_c, _r);
    }//()




//======================================================================================================================
//----CIRCLE and ORIENTED RECTANGLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(const circle2d_t<T>&_c, const oriented_rectangle2d_t<T> &_or)
    {
        circle2d_t<T> circle{to_local(_or, _c.position), _c.radius};
        return intersection(circle, local_rectangle(_or));
    }//()

    template<typename T> constexpr bool intersection(const oriented_rectangle2d_t<T> &_or, const circle2d_t<T>&_c)
    {
        return intersection(_c, _or);
    }//()




//======================================================================================================================
//----RECTANGLE and RECTANGLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(const rectangle2d_t<T> &_a, const rectangle2d_t<T> &_b)
    {
        vec2_t<T> aMin = rectangle2d_t<T>::min(_a);
        vec2_t<T> aMax = rectangle2d_t<T>::max(_a);
        vec2_t<T> bMin = rectangle2d_t<T>::min(_b);
        vec2_t<T> bMax = rectangle2d_t<T>::max(_b);

        bool x = eml::islessequal(bMin.x, aMax.x) && eml::islessequal(aMin.x, bMax.x);
        bool y = eml::islessequal(bMin.y, aMax.y) && eml::islessequal(aMin.y, bMax.y);
        return x && y;
    }//()




//======================================================================================================================
//----RECTANGLE and ORIENTED RECTANGLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(const rectangle2d_t<T> &_r, const oriented_rectangle2d_t<T> &_or)
    {
        return intersection_sat(_r, _or);
    }//()

    template<typename T> constexpr bool intersection(const oriented_rectangle2d_t<T> &_or, const rectangle2d_t<T> &_r)
    {
        return intersection(_r, _or);
    }//()




//======================================================================================================================
//----ORIENTED RECTANGLE and ORIENTED RECTANGLE
//======================================================================================================================

    template<typename T> constexpr bool intersection(const oriented_rectangle2d_t<T> &_a, const oriented_rectangle2d_t<T> &_b)
    {
        // _b in the local space of _a
        oriented_rectangle2d_t<T> local = _b;
        local.position = to_local(_a, _b.position);
        local.rotation = _b.rotation - _a.rotation;

        return intersection_sat(local_rectangle(_a), local);
    }//()



}//{}



#endif //EDERA_MATH_INTERSECTIONS_2D_H
