//
// Created by Fabio Gagliardi on 3/16/2017.
//

#ifndef EDERA_MATH_PLANE_H
#define EDERA_MATH_PLANE_H

#include "vec.h"
#include "mat.h"

namespace eml{


    // the points p of the plane satisfy  dot(normal, p) == distance
    // (normal normalized: distance is the signed distance of the plane from the origin)
    template <typename T>
    struct plane_t
    {
        vec3_t<T> normal;
        T distance;

        constexpr plane_t()
                : normal{0, 0, 0}
                , distance{0}
        {}//()


        constexpr plane_t(vec3_t<T> _n, T dist)
                : normal{_n}
                , distance{dist}
        {}//()


        constexpr plane_t(const plane_t &_p)
                : normal{_p.normal}
                , distance{_p.distance}
        {}//()


        constexpr plane_t &operator=(const plane_t &_p)
        {
            normal = _p.normal;
            distance = _p.distance;
            return *this;
        }//()



        //==============
        //----CREATE  (from three points, counterclockwise)
        //==============

        static constexpr plane_t create(vec3_t<T> _a, vec3_t<T> _b, vec3_t<T> _c)
        {
            plane_t tmp;

            tmp.normal = normalize(cross(_b - _a, _c - _a));
            tmp.distance = dot(tmp.normal, _a);

            return tmp;
        }//()




        //==================
        //----TEST POINT  (signed distance: > 0 in front, < 0 behind, 0 on the plane)
        //===================

        static constexpr T test_point(const plane_t &_plane, vec3_t<T> _point)
        {
            return dot(_point, _plane.normal) - _plane.distance;
        }//()



        //==================
        //----OVERLAP  (the point shared by three planes: zero when it does not exist)
        //===================
        static constexpr vec3_t<T> overlap(const plane_t<T> &_a, const plane_t<T> &_b, const plane_t<T> &_c)
        {
            mat3_t<T> coef{
                    _a.normal.x, _a.normal.y, _a.normal.z,
                    _b.normal.x, _b.normal.y, _b.normal.z,
                    _c.normal.x, _c.normal.y, _c.normal.z
            };//<

            vec3_t<T> sls{_a.distance, _b.distance, _c.distance};
            return mat_cramer_solver(coef, sls);
        }//()


    };//[]


}//{}

#endif //EDERA_MATH_PLANE_H
