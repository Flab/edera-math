//
// Created by Fabio Gagliardi on 3/25/2017.
//

#ifndef EDERA_MATH_N_VEC_H
#define EDERA_MATH_N_VEC_H

#include "rn_types.h"
#include "eml/common_math.h"


namespace eml{

//======================================================================================================================
//----COMPARE  (true when all the components are equal)
//======================================================================================================================

    template<typename T, size_t N> constexpr bool isequal(const vecn_t<T, N> &_a, const vecn_t<T, N> &_b)
    {
        for(size_t i = 0; i < N; ++i){
            if(!eml::isequal<T>(_a[i], _b[i]))
                return false;
        }//-
        return true;
    }//()




//======================================================================================================================
//----DOT
//======================================================================================================================

    template<typename T, size_t N> constexpr T dot(const vecn_t<T, N> &_a, const vecn_t<T, N> &_b)
    {
        T r = T(0);
        for(size_t i = 0; i < N; ++i)
            r += _a[i] * _b[i];
        return r;
    }//()




//======================================================================================================================
//----LENGTH SQUARE
//======================================================================================================================

    template<typename T, size_t N> constexpr T length_sq(const vecn_t<T, N> &_v)
    {
        return dot(_v, _v);
    }//()




//======================================================================================================================
//----LENGTH
//======================================================================================================================

    template<typename T, size_t N> constexpr T length(const vecn_t<T, N> &_v)
    {
        return eml::sqrt(dot(_v, _v));
    }//()




//======================================================================================================================
//----DISTANCE
//======================================================================================================================

    template<typename T, size_t N> constexpr T distance_sq(const vecn_t<T, N> &_a, const vecn_t<T, N> &_b)
    {
        T r = T(0);
        for(size_t i = 0; i < N; ++i){
            T tmp = _b[i] - _a[i];
            r += (tmp * tmp);
        }//-
        return r;
    }//()

    template<typename T, size_t N> constexpr T distance(const vecn_t<T, N> &_a, const vecn_t<T, N> &_b)
    {
        return eml::sqrt(distance_sq(_a, _b));
    }//()




//======================================================================================================================
//----NORMALIZE  (returns a new vector)
//======================================================================================================================

    template<typename  T,size_t N> constexpr vecn_t<T, N> normalized(const vecn_t<T, N> &_v)
    {
        T rd = T(1) / length(_v);

        vecn_t<T, N> tmp{};
        for(size_t i = 0; i < N; ++i)
            tmp[i] = _v[i] * rd;
        return tmp;
    }//()




//======================================================================================================================
//----NORMALIZE  (in place)
//======================================================================================================================

    template<typename  T,size_t N> constexpr void normalize(vecn_t<T, N> &_v)
    {
        T rd = T(1) / length(_v);

        for(size_t i = 0; i < N; ++i)
            _v[i] = _v[i] * rd;
    }//()




}//{}

#endif //EDERA_MATH_N_VEC_H
