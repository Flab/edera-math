//
// Created by Fabio Gagliardi on 3/16/2017.
//

#ifndef EDERA_MATH_TRIANGLE_H
#define EDERA_MATH_TRIANGLE_H

#include "vec.h"

namespace eml{


    //----[triangle 2d]
    template <typename T>
    struct triangle2d_t
    {
        vec2_t<T> a{};
        vec2_t<T> b{};
        vec2_t<T> c{};

        constexpr triangle2d_t()=default;


        constexpr triangle2d_t(const vec2_t<T> &_a, const vec2_t<T> &_b, const vec2_t<T> &_c)
                :a{_a}
                ,b{_b}
                ,c{_c}
        {}//()


        constexpr triangle2d_t(const triangle2d_t &_t)
                :a{_t.a}
                ,b{_t.b}
                ,c{_t.c}
        {}//()


        constexpr triangle2d_t& operator =(const triangle2d_t &_t){
            a = _t.a;
            b = _t.b;
            c = _t.c;
            return *this;
        }//()

        constexpr const vec2_t<T>& operator [](uint32_t i)const{
            return (i == 0) ? a : ((i == 1) ? b : c);
        }//()

        constexpr vec2_t<T>& operator [](uint32_t i){
            return (i == 0) ? a : ((i == 1) ? b : c);
        }//()
    };//[]



    //----[triangle 3d]
    template<typename T>
    struct triangle_t
    {
        vec3_t<T> a{};
        vec3_t<T> b{};
        vec3_t<T> c{};

        constexpr triangle_t()=default;


        constexpr triangle_t(const vec3_t<T> &_a, const vec3_t<T> &_b, const vec3_t<T> &_c)
                :a{_a}
                ,b{_b}
                ,c{_c}
        {}//()


        constexpr triangle_t(const triangle_t &_t)
                :a{_t.a}
                ,b{_t.b}
                ,c{_t.c}
        {}//()


        constexpr triangle_t& operator =(const triangle_t &_t){
            a = _t.a;
            b = _t.b;
            c = _t.c;
            return *this;
        }//()

        constexpr const vec3_t<T>& operator [](uint32_t i)const{
            return (i == 0) ? a : ((i == 1) ? b : c);
        }//()

        constexpr vec3_t<T>& operator [](uint32_t i){
            return (i == 0) ? a : ((i == 1) ? b : c);
        }//()
    };//[]



//======================================================================================================================
//----BARYCENTRIC COORDINATES  (weights of a, b, c: in 2d only the weights of a and b, the third is 1 - x - y)
//======================================================================================================================

#define BARYCENTRIC_COORDINATES(TYPE, triangle, point) \
    TYPE p_a = (point) - (triangle).a; \
    TYPE p_b = (point) - (triangle).b; \
    TYPE p_c = (point) - (triangle).c; \
    \
    TYPE a_b = (triangle).b - (triangle).a; \
    TYPE a_c = (triangle).c - (triangle).a; \
    TYPE c_a = (triangle).a - (triangle).c; \
    TYPE b_c = (triangle).c - (triangle).b; \
    TYPE c_b = (triangle).b - (triangle).c;


    template<typename T> constexpr vec2_t<T> barycentric_coordinates(const triangle2d_t<T> &_triangle, const vec2_t<T> &_point)
    {
        BARYCENTRIC_COORDINATES(vec2_t<T>, _triangle, _point)
        (void)p_c;
        (void)c_a;

        vec2_t<T> tmp = a_b - projection(a_b, c_b);
        T x = T(1) - (dot(tmp,p_a)) / dot(tmp,a_b);

        tmp = b_c - projection(b_c, a_c);
        T y = T(1) - (dot(tmp,p_b)) / dot(tmp,b_c);

        return vec2_t<T>{x,y};
    }//()

    template<typename T> constexpr vec3_t<T> barycentric_coordinates(const triangle_t<T> &_triangle, vec3_t<T> _point)
    {
        BARYCENTRIC_COORDINATES(vec3_t<T>, _triangle, _point)

        vec3_t<T> tmp = a_b - projection(a_b, c_b);
        T x = T(1) - (dot(tmp,p_a)) / dot(tmp,a_b);

        tmp = b_c - projection(b_c, a_c);
        T y = T(1) - (dot(tmp,p_b)) / dot(tmp,b_c);

        tmp = c_a - projection(c_a, a_b);
        T z = T(1) - (dot(tmp,p_c)) / dot(tmp,c_a);

        return vec3_t<T>{x,y,z};
    }//()

#undef BARYCENTRIC_COORDINATES




}//{}

#endif //EDERA_MATH_TRIANGLE_H
