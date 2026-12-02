//
// Created by Fabio Gagliardi on 3/17/2017.
//

#ifndef EDERA_MATH_INTERPOLATION_H
#define EDERA_MATH_INTERPOLATION_H

#include "vec.h"
#include "quat.h"

namespace eml{



//======================================================================================================================
//----SMOOTHSTEP  (0 for t <= a, 1 for t >= b, smooth in between)
//======================================================================================================================

    //----[scalar]
    template<typename T> constexpr T smoothstep(T a, T b, T t)
    {
        T tmp = clamp((t - a) / (b - a), T(0), T(1));
        return  tmp * tmp * (T(3) - T(2) * tmp);
    }//()

    template<typename T> constexpr T smoothstep_perlin(T a, T b, T t)
    {
        T tmp = clamp((t - a) / (b - a), T(0), T(1));
        return  tmp * tmp * tmp * (tmp  * (tmp * T(6) - T(15)) + T(10));
    }//()


    //----[vec2]
    template<typename T> constexpr vec2_t<T> smoothstep(vec2_t<T> _a, vec2_t<T> _b, T t)
    {
        vec2_t<T> tmp = (t - _a) / (_b - _a);
        tmp = vec2_t<T>{clamp(tmp.x, T(0), T(1)), clamp(tmp.y, T(0), T(1))};
        return tmp * tmp * (T(3) - tmp * T(2));
    }//()


    //----[vec3]
    template<typename T> constexpr vec3_t<T> smoothstep(vec3_t<T> _a, vec3_t<T> _b, T t)
    {
        vec3_t<T> tmp = (t - _a) / (_b - _a);
        tmp = vec3_t<T>{clamp(tmp.x, T(0), T(1)), clamp(tmp.y, T(0), T(1)), clamp(tmp.z, T(0), T(1))};
        return tmp * tmp * (T(3) - tmp * T(2));
    }//()




}//{}

#endif //EDERA_MATH_INTERPOLATION_H
