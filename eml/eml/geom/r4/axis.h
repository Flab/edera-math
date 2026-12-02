//
// Created by Fabio Gagliardi on 3/16/2017.
//

#ifndef EDERA_MATH_AXIS_H
#define EDERA_MATH_AXIS_H

#include "r4_types.h"

#include "bounding_boxes.h"
#include "rectangle.h"
#include "triangle.h"
#include "points.h"

namespace eml{




//======================================================================================================================
//----PROJECTION 2D
//======================================================================================================================

    template<typename T>
    struct axis_proj2d_t
    {
        T min{0};
        T max{0};

        constexpr axis_proj2d_t()= default;

        constexpr axis_proj2d_t(T pMin, T pMax)
                :min{pMin}
                ,max{pMax}
        {}//()

        constexpr axis_proj2d_t(const axis_proj2d_t &_p)
                :min{_p.min}
                ,max{_p.max}
        {}//()


        constexpr axis_proj2d_t& operator =(const axis_proj2d_t &_p) {
            min = _p.min;
            max = _p.max;
            return *this;
        }//()


        //----[RECTANGLE PROJECTION INTERVAL]
        static constexpr axis_proj2d_t interval(const rectangle2d_t<T> &_rect ,vec2_t<T> _axis)
        {
            vec2_t<T> min = rectangle2d_t<T>::min(_rect);
            vec2_t<T> max = rectangle2d_t<T>::max(_rect);

            vec2_t<T> vertices[] = {
                    vec2_t<T>{min.x, min.y}, vec2_t<T>{min.x, max.y},
                    vec2_t<T>{max.x, max.y}, vec2_t<T>{max.x, min.y}
            };//[]

            axis_proj2d_t tmp;
            tmp.max = tmp.min = dot(_axis, vertices[0]);

            for(uint32_t i = 0; i < 4; ++i){
                T proj = dot(_axis, vertices[i]);
                if(eml::isless(proj, tmp.min))
                    tmp.min = proj;
                if(eml::isgreater(proj, tmp.max))
                    tmp.max = proj;
            }//-

            return tmp;
        }//()


        //----[ORIENTED RECTANGLE PROJECTION INTERVAL]  (rotation in degrees)
        static constexpr axis_proj2d_t interval(const oriented_rectangle2d_t<T> &_rect ,vec2_t<T> _axis)
        {
            T theta = deg_to_rad(_rect.rotation);
            vec2_t<T> ax{ eml::cos(theta), eml::sin(theta)};
            vec2_t<T> ay{-eml::sin(theta), eml::cos(theta)};
            ax *= _rect.halfext.x;
            ay *= _rect.halfext.y;

            vec2_t<T> vertices[] = {
                    _rect.position + ax + ay, _rect.position + ax - ay,
                    _rect.position - ax + ay, _rect.position - ax - ay
            };//[]

            axis_proj2d_t tmp;
            tmp.max = tmp.min = dot(_axis, vertices[0]);
            for(uint32_t i = 1; i < 4; ++i){
                T proj = dot(_axis, vertices[i]);
                if(eml::isless(proj, tmp.min))
                    tmp.min = proj;
                if(eml::isgreater(proj, tmp.max))
                    tmp.max = proj;
            }//-

            return tmp;
        }//()
    };//[]


//======================================================================================================================
//----PROJECTION 3D
//======================================================================================================================

    template <typename  T>
    struct axis_proj_t
    {
        T min{0};
        T max{0};

        constexpr axis_proj_t() = default;

        constexpr axis_proj_t(T pMin, T pMax)
                : min{pMin}
                , max{pMax}
        {}//()

        constexpr axis_proj_t(const axis_proj_t &_p)
                : min{_p.min}
                , max{_p.max}
        {}//()


        constexpr axis_proj_t &operator=(const axis_proj_t &_p)
        {
            min = _p.min;
            max = _p.max;
            return *this;
        }//()




        //----[AXIS ALIGNED BOUNDING BOX PROJECTION INTERVAL]
        static constexpr axis_proj_t interval(const aabb_t<T> &_aabb, vec3_t<T> _axis)
        {
            vec3_t<T> min = aabb_t<T>::min(_aabb);
            vec3_t<T> max = aabb_t<T>::max(_aabb);

            vec3_t<T> vertices[] = {
                    vec3_t<T>{min.x, max.y, max.z},
                    vec3_t<T>{min.x, max.y, min.z},
                    vec3_t<T>{min.x, min.y, max.z},
                    vec3_t<T>{min.x, min.y, min.z},
                    vec3_t<T>{max.x, max.y, max.z},
                    vec3_t<T>{max.x, max.y, min.z},
                    vec3_t<T>{max.x, min.y, max.z},
                    vec3_t<T>{max.x, min.y, min.z}
            };//<

            axis_proj_t interval;
            interval.min = interval.max = dot(_axis, vertices[0]);

            for (uint32_t i = 0; i < 8; ++i) {
                T proj = dot(_axis, vertices[i]);
                interval.min = (isless(proj, interval.min)) ? proj : interval.min;
                interval.max = (isgreater(proj, interval.max)) ? proj : interval.max;
            }//-

            return interval;
        }//()


        //----[ORIENTD BOUNDING BOX PROJECTION INTERVAL]
        static constexpr axis_proj_t interval(const obb_t<T> &_obb,  vec3_t<T> _axis)
        {
            vec3_t<T> center = _obb.position;
            vec3_t<T> extens = _obb.size;
            vec3_t<T> base[] = { _obb.orientation.x, _obb.orientation.y, _obb.orientation.z };//<


            vec3_t<T> ex = base[0] * extens.x;
            vec3_t<T> ey = base[1] * extens.y;
            vec3_t<T> ez = base[2] * extens.z;

            vec3_t<T> vertices[8] = {
                    center + ex + ey + ez,
                    center + ex + ey - ez,
                    center + ex - ey + ez,
                    center + ex - ey - ez,
                    center - ex + ey + ez,
                    center - ex + ey - ez,
                    center - ex - ey + ez,
                    center - ex - ey - ez
            };//<


            axis_proj_t interval;
            interval.min = interval.max = dot(_axis, vertices[0]);
            for(uint8_t i = 1; i < 8 ; ++i){
                T proj = dot(_axis, vertices[i]);

                interval.min = (isless   (proj, interval.min)) ? proj : interval.min;
                interval.max = (isgreater(proj, interval.max)) ? proj : interval.max;
            }//-

            return interval;
        }//()


        //----[TRIANGLE PROJECTION INTERVAL]
        static constexpr axis_proj_t interval(const triangle_t<T> &_triangle, vec3_t<T>  _axis)
        {
            axis_proj_t interval;
            interval.min = interval.max = dot(_axis, _triangle.a);
            for(uint8_t i = 1; i < 3; ++i){
                T tmp = dot(_axis, _triangle[i]);
                interval.min = eml::min(interval.min, tmp);
                interval.max = eml::max(interval.max, tmp);
            }//-
            return interval;
        }//()
    };//[]



//======================================================================================================================
//----AIRCRAFT  PRINCIPAL AXIS
//======================================================================================================================

    template <typename T>
    struct ap_axis_t
    {
        T pitch{0.f};
        T yaw  {0.f};
        T roll {0.f};

        constexpr ap_axis_t()=default;

        constexpr ap_axis_t(const ap_axis_t &_a)
                :pitch{_a.pitch}
                ,yaw  {_a.yaw}
                ,roll {_a.roll}
        {}//()

        constexpr ap_axis_t& operator =(const ap_axis_t &_a){
            pitch = _a.pitch;
            yaw   = _a.yaw;
            roll  = _a.roll;
            return *this;
        }//()

        constexpr ap_axis_t(T p, T y, T r)
                :pitch{p}
                ,yaw  {y}
                ,roll {r}
        {}//{}
    };//[]



}//{}

#endif //EDERA_MATH_AXIS_H
