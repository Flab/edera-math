//
// Created by Fabio Gagliardi on 3/16/2017.
//

#ifndef EDERA_MATH_PIVOT_H
#define EDERA_MATH_PIVOT_H

#include "vec.h"

namespace eml{


    template<typename T>
    struct pivot2d_t
    {
        vec2_t<T> x;
        vec2_t<T> y;


        constexpr pivot2d_t()
                :x{T(1), T(0)}
                ,y{T(0), T(1)}
        {}//()

        constexpr pivot2d_t(const pivot2d_t &_p)
                :x{_p.x}
                ,y{_p.y}
        {}//()


        constexpr pivot2d_t& operator =(const pivot2d_t &_p){
            x = _p.x;
            y = _p.y;
            return *this;
        }//()
    };//[]


    template <typename T>
    struct pivot_t
    {
        vec3_t<T> x{};
        vec3_t<T> y{};
        vec3_t<T> z{};

        constexpr pivot_t()
                :x{T(1), T(0), T(0)}
                ,y{T(0), T(1), T(0)}
                ,z{T(0), T(0), T(1)}
        {}//()

        constexpr pivot_t(const pivot_t &_p)
                :x{_p.x}
                ,y{_p.y}
                ,z{_p.z}
        {}//()


        constexpr pivot_t& operator =(const pivot_t &_p){
            x = _p.x;
            y = _p.y;
            z = _p.z;
            return *this;
        }//()
    };//[]





//======================================================================================================================
//----COMPARE
//======================================================================================================================

    template<typename T> constexpr bool operator ==(const pivot2d_t<T> &_a, const pivot2d_t<T> &_b)
    {
        return isequal(_a.x, _b.x) && isequal(_a.y, _b.y);
    }//()

    template<typename T> constexpr  bool operator !=(const pivot2d_t<T> &_a, const pivot2d_t<T> &_b)
    {
        return !(_a == _b);
    }//()



    template<typename T> constexpr  bool operator ==(const pivot_t<T> &_a, const pivot_t<T> &_b)
    {
        return isequal(_a.x, _b.x) && isequal(_a.y, _b.y) && isequal(_a.z, _b.z);
    }//()

    template<typename T> constexpr  bool operator !=(const pivot_t<T> &_a, const pivot_t<T> &_b)
    {
        return !(_a == _b);
    }//()



}//{}

#endif //EDERA_MATH_PIVOT_H
