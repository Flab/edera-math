//
// Created by Fabio Gagliardi on 3/17/2017.
//

#ifndef EDERA_MATH_CURVES_H
#define EDERA_MATH_CURVES_H

#include "vec.h"
#include "quat.h"

namespace eml{



//======================================================================================================================
//----BEZIER
//======================================================================================================================

    //----quadratic
    template<typename T> constexpr T bezier_quadratic_scalar(T a, T b, T c, T t)
    {
        T tm1   = T(1) - t;
        T tm1_2 = tm1 * tm1;
        T t2    = t   * t;

        return (a *  tm1_2)             +
               (b *  (tm1 * T(2) * t))  +
               (c *  t2);
    }//()

    template<typename T> constexpr vec3_t<T> bezier_quadratic(vec3_t<T> _a,
                                                              vec3_t<T> _b,
                                                              vec3_t<T> _c,
                                                              T t)
    {
        T tm1   = T(1) - t;
        T tm1_2 = tm1 * tm1;
        T t2    = t   * t;

        return (_a *  tm1_2)             +
               (_b *  (tm1 * T(2) * t))  +
               (_c *  t2);
    }//()



    //----cubic
    template<typename T> constexpr T bezier_cubic(T a, T b, T c, T d, T t)
    {
        T tm1   = T(1) - t;
        T tm1_2 = tm1 * tm1;
        T tm1_3 = tm1_2 * tm1;
        T t2    = t  * t;
        T t3    = t2 * t;

        return  (a * tm1_3)               +
                (b * (tm1_2 * T(3) * t )) +
                (c * (tm1   * T(3) * t2)) +
                (d * t3);
    }//()

    template<typename T> constexpr vec3_t<T> bezier_cubic(vec3_t<T> _a,
                                                          vec3_t<T> _b,
                                                          vec3_t<T> _c,
                                                          vec3_t<T> _d,
                                                          T t)
    {
        T tm1   = T(1) - t;
        T tm1_2 = tm1 * tm1;
        T tm1_3 = tm1_2 * tm1;
        T t2    = t  * t;
        T t3    = t2 * t;

        return (_a * tm1_3)               +
               (_b * (tm1_2 * T(3) * t )) +
               (_c * (tm1   * T(3) * t2)) +
               (_d * t3);
    }//()





//======================================================================================================================
//----HERMITE  (p0, p1 points, m0, m1 tangents)
//======================================================================================================================

    template<typename T> constexpr T hermite_cubic_scalar(T p0, T m0, T p1, T m1, T t)
    {
        T t2 = t * t;
        T t3 = t2 * t;

        return (p0 *  (T(2) * t3  -  T(3) * t2  +  T(1))) +
               (m0 *  (t3  -  T(2) * t2  + t ))           +
               (p1 *  (T(-2)* t3  +  T(3) * t2))          +
               (m1 *  (t3 - t2));//<
    }//()


    template<typename T> constexpr vec3_t<T>  hermite_cubic(vec3_t<T> _p0,
                                                            vec3_t<T> _m0,
                                                            vec3_t<T> _p1,
                                                            vec3_t<T> _m1,
                                                            T t)
    {
        T t2 = t * t;
        T t3 = t2 * t;

        return (_p0 *  (T(2) * t3  -  T(3) * t2  +  T(1))) +
               (_m0 *  (t3  -  T(2) * t2  + t ))           +
               (_p1 *  (T(-2)* t3  +  T(3) * t2))          +
               (_m1 *  (t3 - t2));//<
    }//()

    template<typename T> constexpr quat_t<T>  hermite_cubic(const quat_t<T> &_p0,
                                                            const quat_t<T> &_m0,
                                                            const quat_t<T> &_p1,
                                                            const quat_t<T> &_m1,
                                                            T t)
    {
        T t2 = t * t;
        T t3 = t2 * t;

        return (_p0 *  (T(2) * t3  -  T(3) * t2  +  T(1))) +
               (_m0 *  (t3  -  T(2) * t2  + t ))           +
               (_p1 *  (T(-2)* t3  +  T(3) * t2))          +
               (_m1 *  (t3 - t2));//<
    }//()




//======================================================================================================================
//----CATMULL-ROM  (the curve goes from _b (t = 0) to _c (t = 1), _a and _d are the control points)
//======================================================================================================================

    template<typename T> constexpr vec3_t<T>  catmull_rom(vec3_t<T> _a,
                                                          vec3_t<T> _b,
                                                          vec3_t<T> _c,
                                                          vec3_t<T> _d,
                                                          T t)
    {
        T t2 = t * t;
        T t3 = t2 * t;

        vec3_t<T> a = _b * T(2);
        vec3_t<T> b = (_c - _a) * t;
        vec3_t<T> c = ((_a * T(2)) - (_b * T(5)) + (_c * T(4)) - _d) * t2;
        vec3_t<T> d = ((_b * T(3)) - _a - (_c * T(3)) + _d) * t3;

        return (a + b + c + d) * T(0.5);
    }//()




}//{}

#endif //EDERA_MATH_CURVES_H
