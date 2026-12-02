//
// Created by Fabio Gagliardi on 3/16/2017.
//

#ifndef EDERA_MATH_CIRCLE_H
#define EDERA_MATH_CIRCLE_H

#include "vec.h"

namespace eml{

    template <typename T>
    struct circle2d_t
    {
        vec2_t<T> position{};
        T    radius  {0};

        constexpr circle2d_t()= default;

        constexpr circle2d_t(vec2_t<T> _p, T r)
                :position{_p}
                ,radius  {r}
        {}//()


        constexpr circle2d_t(const  circle2d_t &_c)
                :position{_c.position}
                ,radius  {_c.radius}
        {}//()


        constexpr circle2d_t& operator =(const circle2d_t &_c){
            position = _c.position;
            radius   = _c.radius;
            return *this;
        }//()




        //=============
        //----BOUND  (circle centered in the centroid that contains all the points)
        //=============

        static constexpr circle2d_t bound(const vec2_t<T> *_points, size_t size)
        {
            vec2_t<T> center{};
            for(size_t i = 0; i < size; ++i)
                center += _points[i];
            center /= T(size);

            T radius2 = T(0);
            for(size_t i = 0; i < size; ++i){
                T dist = length_sq(center - _points[i]);
                if(isgreater(dist, radius2))
                    radius2 = dist;
            }//-

            return circle2d_t{center, eml::sqrt(radius2)};
        }//()

        // _points is an array of packed x,y values: size is the number of values (2 per point)
        static constexpr circle2d_t bound(const T *_points, size_t size)
        {
            size_t count = size / 2;

            vec2_t<T> center{};
            for(size_t i = 0; i < count; ++i)
                center += vec2_t<T>{_points[i * 2], _points[i * 2 + 1]};
            center /= T(count);

            T radius2 = T(0);
            for(size_t i = 0; i < count; ++i){
                T dist = length_sq(center - vec2_t<T>{_points[i * 2], _points[i * 2 + 1]});
                if(isgreater(dist, radius2))
                    radius2 = dist;
            }//-

            return circle2d_t{center, eml::sqrt(radius2)};
        }//()
    };//[]


}//{}


#endif //EDERA_MATH_CIRCLE_H
