//
// Created by Fabio Gagliardi on 3/17/2017.
//

#ifndef EDERA_MATH_SPHERE_H
#define EDERA_MATH_SPHERE_H

#include "vec.h"
#include "mat.h"

namespace eml{

    template<typename T>
    struct sphere_t
    {
        vec3_t<T> position;
        T   radius;

        constexpr sphere_t()
                :position{T(0), T(0), T(0)}
                ,radius  {T(0)}
        {}//()

        constexpr sphere_t(vec3_t<T> _p, T r)
                :position{_p}
                ,radius  {r}
        {}//()


        constexpr sphere_t(const sphere_t &_s)
                :position{_s.position}
                ,radius  {_s.radius}
        {}//()


        constexpr sphere_t& operator =(const sphere_t &_s){
            position = _s.position;
            radius   = _s.radius;
            return *this;
        }//()


        //============
        //----GROW  (the smallest sphere that contains the sphere and the point)
        //============

        static constexpr sphere_t grown(const sphere_t &_s, vec3_t<T> _p)
        {
            sphere_t tmp = _s;
            vec3_t<T> d = _p - _s.position;
            T dist2 = length_sq(d);

            if (isgreater(dist2, _s.radius * _s.radius)) {
                T dist = eml::sqrt(dist2);
                T newRadius = (_s.radius + dist) * T(0.5);
                tmp.position = _s.position + d * ((newRadius - _s.radius) / dist);
                tmp.radius   = newRadius;
            }//-

            return tmp;
        }//()

        static constexpr sphere_t& grow(sphere_t &_s, vec3_t<T> _p)
        {
            _s = grown(_s, _p);
            return _s;
        }//()



        //==============
        //----CREATE
        //===============

        static constexpr sphere_t create(vec3_t<T> _min, vec3_t<T> _max)
        {
            sphere_t tmp;
            tmp.position = (_min + _max) * T(0.5);
            tmp.radius   = distance(_max, tmp.position);
            return tmp;
        }//()



        //===============================
        //----CREATE FROM EIGEN VECTOR  (sphere along the principal axis of the points)
        //===============================
        static constexpr sphere_t create_from_eigen_vector(const vec3_t<T> *_vertices, size_t count, size_t iterations)
        {
            vec3_t<T> ev = mat_eigen_vector(_vertices, count, iterations);

            vec3_t<T> min;
            vec3_t<T> max;
            extreme_points_along_direction(_vertices, count, ev, min, max);

            return sphere_t{(min + max) * T(0.5), distance(max, min) * T(0.5)};
        }//()
    };//[]



}//{}

#endif //EDERA_MATH_SPHERE_H
