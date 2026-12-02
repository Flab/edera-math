//
// Created by Fabio Gagliardi on 3/16/2017.
//

#ifndef EDERA_MATH_RECTANGLE_H
#define EDERA_MATH_RECTANGLE_H

#include "vec.h"


namespace eml{


    //----[rectangle 2d]  (origin = center, size = full size)
    template<typename T>
    struct rectangle2d_t
    {
        vec2_t<T> origin{0, 0};
        vec2_t<T> size  {1, 1};


        constexpr rectangle2d_t() = default;


        constexpr rectangle2d_t(vec2_t<T> _o, vec2_t<T> _s)
                :origin{_o}
                ,size  {_s}
        {}//()


        constexpr rectangle2d_t(const rectangle2d_t &_r)
                :origin{_r.origin}
                ,size  {_r.size}
        {}//()

        constexpr rectangle2d_t& operator =(const rectangle2d_t &_r){
            origin = _r.origin;
            size = _r.size;
            return *this;
        }//()



        //==============
        //----CREATE
        //==============
        static constexpr rectangle2d_t create(vec2_t<T> _min, vec2_t<T> _max)
        {
            return rectangle2d_t{(_min + _max) * T(0.5), _max - _min};
        }//()


        //===============
        //----MIN MAX
        //===============
        static constexpr vec2_t<T> min(const rectangle2d_t &_r){return (_r.size * T(-0.5)) + _r.origin;}
        static constexpr vec2_t<T> max(const rectangle2d_t &_r){return (_r.size * T( 0.5)) + _r.origin;}


        //==============
        //----BOUND
        //==============
        static constexpr rectangle2d_t bound(const vec2_t<T> *_points, size_t size)
        {
            vec2_t<T> min = *_points;
            vec2_t<T> max = *_points;

            for(size_t i = 1; i < size; ++i){
                vec2_t<T> _p = *(_points + i);
                min.x = isless   (_p.x, min.x) ? _p.x : min.x;
                min.y = isless   (_p.y, min.y) ? _p.y : min.y;
                max.x = isgreater(_p.x, max.x) ? _p.x : max.x;
                max.y = isgreater(_p.y, max.y) ? _p.y : max.y;
            }//-

            return create(min, max);
        }//()

        // _points is an array of packed x,y values: size is the number of values (2 per point)
        static constexpr rectangle2d_t bound(const T *_points, size_t size)
        {
            vec2_t<T> min{*_points, *(_points + 1)};
            vec2_t<T> max{*_points, *(_points + 1)};

            for(size_t i = 2; i + 1 < size; i += 2){
                T x = *(_points + i);
                T y = *(_points + (i + 1));

                min.x = isless   (x, min.x) ? x : min.x;
                min.y = isless   (y, min.y) ? y : min.y;
                max.x = isgreater(x, max.x) ? x : max.x;
                max.y = isgreater(y, max.y) ? y : max.y;
            }//-

            return create(min, max);
        }//()
    };//[]



    //----[oriented rectangle 2d]  (position = center, halfext = half size, rotation in degrees)
    template<typename T>
    struct oriented_rectangle2d_t
    {
        vec2_t<T> position{0,0};
        vec2_t<T> halfext {0,0};
        T   rotation {0};

        constexpr oriented_rectangle2d_t()=default;


        constexpr oriented_rectangle2d_t(vec2_t<T> _p, vec2_t<T> _h, T r)
                :position{_p}
                ,halfext {_h}
                ,rotation{r}
        {}//()

        constexpr oriented_rectangle2d_t(const oriented_rectangle2d_t &_r)
                :position{_r.position}
                ,halfext {_r.halfext}
                ,rotation{_r.rotation}
        {}//()


        constexpr oriented_rectangle2d_t& operator =(const oriented_rectangle2d_t &_r){
            position = _r.position;
            halfext  = _r.halfext;
            rotation = _r.rotation;
            return *this;
        }//()
    };//[]




    //----[rectangle 3d]  (origin = center, size = full size)
    template<typename T>
    struct rectangle_t
    {
        vec3_t<T> origin{0, 0, 0};
        vec3_t<T> size  {1, 1, 1};


        constexpr rectangle_t() = default;


        constexpr rectangle_t(vec3_t<T> _o, vec3_t<T> _s)
                :origin{_o}
                ,size  {_s}
        {}//()


        constexpr rectangle_t(const rectangle_t &_r)
                :origin{_r.origin}
                ,size  {_r.size}
        {}//()

        constexpr rectangle_t& operator =(const rectangle_t &_r){
            origin = _r.origin;
            size = _r.size;
            return *this;
        }//()



        //==============
        //----CREATE
        //==============
        static constexpr rectangle_t create(vec3_t<T> _min, vec3_t<T> _max)
        {
            return rectangle_t{(_min + _max) * T(0.5), _max - _min};
        }//()




        //==============
        //----BOUND
        //==============
        static constexpr rectangle_t bound(const vec3_t<T> *_points, size_t size)
        {
            vec3_t<T> min = *_points;
            vec3_t<T> max = *_points;

            for(size_t i = 1; i < size; ++i){
                vec3_t<T> _p = *(_points + i);
                min.x = isless   (_p.x, min.x) ? _p.x : min.x;
                min.y = isless   (_p.y, min.y) ? _p.y : min.y;
                min.z = isless   (_p.z, min.z) ? _p.z : min.z;
                max.x = isgreater(_p.x, max.x) ? _p.x : max.x;
                max.y = isgreater(_p.y, max.y) ? _p.y : max.y;
                max.z = isgreater(_p.z, max.z) ? _p.z : max.z;
            }//-

            return create(min, max);
        }//()

        // _points is an array of packed x,y,z values: size is the number of values (3 per point)
        static constexpr rectangle_t bound(const T *_points, size_t size)
        {
            vec3_t<T> min{*_points, *(_points + 1), *(_points + 2)};
            vec3_t<T> max{*_points, *(_points + 1), *(_points + 2)};

            for(size_t i = 3; i + 2 < size; i += 3){
                T x = *(_points + i);
                T y = *(_points + (i + 1));
                T z = *(_points + (i + 2));

                min.x = isless   (x, min.x) ? x : min.x;
                min.y = isless   (y, min.y) ? y : min.y;
                min.z = isless   (z, min.z) ? z : min.z;
                max.x = isgreater(x, max.x) ? x : max.x;
                max.y = isgreater(y, max.y) ? y : max.y;
                max.z = isgreater(z, max.z) ? z : max.z;
            }//-

            return create(min, max);
        }//()


    };//[]





}//{}


#endif //EDERA_MATH_RECTANGLE_H
