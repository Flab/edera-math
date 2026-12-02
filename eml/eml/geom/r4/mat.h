//
// Created by Fabio Gagliardi on 3/1/2017.
//

#ifndef EDERA_MATH_MAT_H
#define EDERA_MATH_MAT_H

#include "r4_types.h"
#include "quat.h"

namespace eml{


//======================================================================================================================
//----IDENTITY
//======================================================================================================================

    template<typename T> constexpr mat2_t<T> mat2_identity()
    {
        return mat2_t<T>{T(1), T(0),
                         T(0), T(1)};
    }//()

    template<typename T> constexpr mat3_t<T> mat3_identity()
    {
        return mat3_t<T>{T(1), T(0), T(0),
                         T(0), T(1), T(0),
                         T(0), T(0), T(1)};
    }//()

    template<typename T> constexpr mat4_t<T> mat4_identity()
    {
        return mat4_t<T>{T(1), T(0), T(0), T(0),
                         T(0), T(1), T(0), T(0),
                         T(0), T(0), T(1), T(0),
                         T(0), T(0), T(0), T(1)};
    }//()




//======================================================================================================================
//----COMMONS
//======================================================================================================================

    //============
    //----MAT2
    //============

    template<typename T> constexpr mat2_t<T> operator +(const mat2_t<T> &_a, const mat2_t<T> &_b)
    {
        return mat2_t<T>{_a.r0 + _b.r0, _a.r1 + _b.r1};
    }//()
    template<typename T> constexpr mat2_t<T> operator -(const mat2_t<T> &_a, const mat2_t<T> &_b)
    {
        return mat2_t<T>{_a.r0 - _b.r0, _a.r1 - _b.r1};
    }//()
    template<typename T> constexpr mat2_t<T> operator *(const mat2_t<T> &_a, T t)
    {
        return mat2_t<T>{_a.r0 * t, _a.r1 * t};
    }//()
    template<typename T> constexpr mat2_t<T> operator /(const mat2_t<T> &_a, T t)
    {
        return mat2_t<T>{_a.r0 / t, _a.r1 / t};
    }//()
    template<typename T> constexpr vec2_t<T> operator *(const mat2_t<T> &_m, const vec2_t<T> &_v)
    {
        return (_v.x * _m.r0) + (_v.y * _m.r1);
    }//()
    template<typename T> constexpr mat2_t<T> operator *(const mat2_t<T> &_a, const mat2_t<T> &_b)
    {
        return mat2_t<T>{_a * _b.r0, _a * _b.r1};
    }//()


    template<typename T> constexpr mat2_t<T>& operator +=(mat2_t<T> &_a, const mat2_t<T> &_b)
    {
        _a = _a + _b;
        return _a;
    }//()
    template<typename T> constexpr mat2_t<T>& operator -=(mat2_t<T> &_a, const mat2_t<T> &_b)
    {
        _a = _a - _b;
        return _a;
    }//()
    template<typename T> constexpr mat2_t<T>& operator *=(mat2_t<T> &_a, const mat2_t<T> &_b)
    {
        _a = _a * _b;
        return _a;
    }//()
    template<typename T> constexpr mat2_t<T>& operator *=(mat2_t<T> &_a, T t)
    {
        _a = _a * t;
        return _a;
    }//()
    template<typename T> constexpr mat2_t<T>& operator /=(mat2_t<T> &_a, T t)
    {
        _a = _a / t;
        return _a;
    }//()



    //============
    //----MAT3  (row-major)
    //============

    template<typename T> constexpr mat3_t<T> operator +(const mat3_t<T> &_a, const mat3_t<T> &_b)
    {
        mat3_t<T> tmp;
        for(uint32_t i = 0; i < 9; ++i)
            tmp.e[i] = _a.e[i] + _b.e[i];
        return tmp;
    }//()
    template<typename T> constexpr mat3_t<T> operator -(const mat3_t<T> &_a, const mat3_t<T> &_b)
    {
        mat3_t<T> tmp;
        for(uint32_t i = 0; i < 9; ++i)
            tmp.e[i] = _a.e[i] - _b.e[i];
        return tmp;
    }//()
    template<typename T> constexpr mat3_t<T> operator *(const mat3_t<T> &_a, T t)
    {
        mat3_t<T> tmp;
        for(uint32_t i = 0; i < 9; ++i)
            tmp.e[i] = _a.e[i] * t;
        return tmp;
    }//()
    template<typename T> constexpr mat3_t<T> operator *(const mat3_t<T> &_a, const mat3_t<T> &_b)
    {
        mat3_t<T> tmp;
        for(uint32_t r = 0; r < 3; ++r){
            for(uint32_t c = 0; c < 3; ++c){
                tmp.at(r, c) = _a.at(r, 0) * _b.at(0, c) +
                               _a.at(r, 1) * _b.at(1, c) +
                               _a.at(r, 2) * _b.at(2, c);
            }//--
        }//-
        return tmp;
    }//()
    template<typename T> constexpr vec3_t<T> operator *(const mat3_t<T> &_m, vec3_t<T> _v)
    {
        return vec3_t<T>{
            _m.e[0] * _v.x + _m.e[1] * _v.y + _m.e[2] * _v.z,
            _m.e[3] * _v.x + _m.e[4] * _v.y + _m.e[5] * _v.z,
            _m.e[6] * _v.x + _m.e[7] * _v.y + _m.e[8] * _v.z
        };//<
    }//()



    //============
    //----MAT4
    //============

    template<typename T> constexpr mat4_t<T> operator +(const mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        return mat4_t<T>{_a.r0 + _b.r0, _a.r1 + _b.r1, _a.r2 + _b.r2, _a.r3 + _b.r3};
    }//()
    template<typename T> constexpr mat4_t<T> operator -(const mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        return mat4_t<T>{_a.r0 - _b.r0, _a.r1 - _b.r1, _a.r2 - _b.r2, _a.r3 - _b.r3};
    }//()
    template<typename T> constexpr mat4_t<T> operator *(const mat4_t<T> &_a, T t)
    {
        return mat4_t<T>{_a.r0 * t, _a.r1 * t, _a.r2 * t, _a.r3 * t};
    }//()
    template<typename T> constexpr mat4_t<T> operator /(const mat4_t<T> &_a, T t)
    {
        return mat4_t<T>{_a.r0 / t, _a.r1 / t, _a.r2 / t, _a.r3 / t};
    }//()
    template<typename T> constexpr vec4_t<T> operator *(const mat4_t<T> &_a, const vec4_t<T> &_b)
    {
        return (_b.x * _a.r0) + (_b.y * _a.r1) + (_b.z * _a.r2) + (_b.w * _a.r3);
    }//()
    // transforms the point (x, y, z, 1): no perspective division
    template<typename T> constexpr vec3_t<T> operator *(const  mat4_t<T> &_a, vec3_t<T> _b)
    {
        vec4_t<T> tmp = (_b.x * _a.r0) + (_b.y * _a.r1) + (_b.z * _a.r2) + _a.r3;
        return tmp.xyz;
    }//()
    template<typename T> constexpr mat4_t<T> operator *(const mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        return mat4_t<T>{_a * _b.r0, _a * _b.r1, _a * _b.r2, _a * _b.r3};
    }//()


    template<typename T> constexpr mat4_t<T>& operator +=(mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        _a = _a + _b;
        return _a;
    }//()
    template<typename T> constexpr mat4_t<T>& operator -=(mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        _a = _a - _b;
        return _a;
    }//()
    template<typename T> constexpr mat4_t<T>& operator *=(mat4_t<T> &_a, T t)
    {
        _a = _a * t;
        return _a;
    }//()
    template<typename T> constexpr mat4_t<T>& operator /=(mat4_t<T> &_a, T t)
    {
        _a = _a / t;
        return _a;
    }//()
    template<typename T> constexpr mat4_t<T>& operator *=(mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        _a = _a * _b;
        return _a;
    }//()




//======================================================================================================================
//----COMPARE  (== is exact, almost_equal uses a threshold)
//======================================================================================================================

    template<typename T> constexpr bool operator ==(const mat2_t<T> &_a, const  mat2_t<T> &_b)
    {
        return isequal(_a.r0, _b.r0) && isequal(_a.r1, _b.r1);
    }//()
    template<typename T> constexpr bool operator !=(const  mat2_t<T> &_a, const  mat2_t<T> &_b)
    {
        return !(_a == _b);
    }//()
    template<typename T> constexpr bool almost_equal(const mat2_t<T> &_a, const  mat2_t<T> &_b, T t = T(0.000001))
    {
        return almost_equal(_a.r0, _b.r0, t) && almost_equal(_a.r1, _b.r1, t);
    }//()


    template<typename T> constexpr bool operator ==(const mat3_t<T> &_a, const  mat3_t<T> &_b)
    {
        for(uint32_t i = 0; i < 9; ++i){
            if(_a.e[i] != _b.e[i])
                return false;
        }//-
        return true;
    }//()
    template<typename T> constexpr bool operator !=(const  mat3_t<T> &_a, const  mat3_t<T> &_b)
    {
        return !(_a == _b);
    }//()
    template<typename T> constexpr bool almost_equal(const mat3_t<T> &_a, const  mat3_t<T> &_b, T t = T(0.000001))
    {
        for(uint32_t i = 0; i < 9; ++i){
            if(!(eml::abs(_a.e[i] - _b.e[i]) < t))
                return false;
        }//-
        return true;
    }//()


    template<typename T> constexpr bool operator ==(const  mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        return isequal(_a.r0, _b.r0) && isequal(_a.r1, _b.r1) &&
               isequal(_a.r2, _b.r2) && isequal(_a.r3, _b.r3);
    }//()
    template<typename T> constexpr bool operator !=(const mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        return !(_a == _b);
    }//()
    template<typename T> constexpr bool almost_equal(const mat4_t<T> &_a, const  mat4_t<T> &_b, T t = T(0.000001))
    {
        return almost_equal(_a.r0, _b.r0, t) && almost_equal(_a.r1, _b.r1, t) &&
               almost_equal(_a.r2, _b.r2, t) && almost_equal(_a.r3, _b.r3, t);
    }//()




//======================================================================================================================
//----TRANSPOSE
//======================================================================================================================

    template<typename T> constexpr mat2_t<T> transpose(const mat2_t<T> &_m)
    {
        return mat2_t<T>{_m.r0.x, _m.r1.x,
                         _m.r0.y, _m.r1.y};
    }//()

    template<typename T> constexpr mat3_t<T> transpose(const mat3_t<T> &_m)
    {
        return mat3_t<T>{_m.e[0], _m.e[3], _m.e[6],
                         _m.e[1], _m.e[4], _m.e[7],
                         _m.e[2], _m.e[5], _m.e[8]};
    }//()

    template<typename T> constexpr mat4_t<T> transpose(const mat4_t<T> &_m)
    {
        return mat4_t<T>{_m.r0.x, _m.r1.x, _m.r2.x, _m.r3.x,
                         _m.r0.y, _m.r1.y, _m.r2.y, _m.r3.y,
                         _m.r0.z, _m.r1.z, _m.r2.z, _m.r3.z,
                         _m.r0.w, _m.r1.w, _m.r2.w, _m.r3.w};
    }//()




//======================================================================================================================
//----COFACTOR R0
//======================================================================================================================
    /* example
                |r1.y r1.z r1.w|
                |r2.y r2.z r2.w|
                |r3.y r3.z r3.w|
            |r1.y| * ( |r2.z| * |r3.w| - |r2.w| * |r3.z|) -
            |r1.z| * ( |r2.y| * |r3.w| - |r2.w| * |r3.y|) +
            |r1.w| * ( |r2.y| * |r3.z| - |r2.z| * |r3.y|)
     */

#define C_TMP_0 (_m.r2.zyy * _m.r3.wwz - _m.r2.wwz * _m.r3.zyy)
#define C_TMP_1 (_m.r2.zxx * _m.r3.wwz - _m.r2.wwz * _m.r3.zxx)
#define C_TMP_2 (_m.r2.yxx * _m.r3.wwy - _m.r2.wwy * _m.r3.yxx)
#define C_TMP_3 (_m.r2.yxx * _m.r3.zzy - _m.r2.zzy * _m.r3.yxx)

    template<typename T> constexpr T cofactor_r0x(const mat4_t<T> &_m){
        vec3_t<T> tmp = _m.r1.yzw * C_TMP_0;
        return tmp.x - tmp.y + tmp.z;
    }//()
    template<typename T> constexpr T cofactor_r0y(const mat4_t<T> &_m){
        vec3_t<T> tmp = _m.r1.xzw * C_TMP_1;
        return tmp.x - tmp.y + tmp.z;
    }//()
    template<typename T> constexpr T cofactor_r0z(const mat4_t<T> &_m){
        vec3_t<T> tmp = _m.r1.xyw * C_TMP_2;
        return tmp.x - tmp.y + tmp.z;
    }//()
    template<typename T> constexpr T cofactor_r0w(const mat4_t<T> &_m){
        vec3_t<T> tmp =  _m.r1.xyz * C_TMP_3;
        return tmp.x - tmp.y + tmp.z;
    }//()




//======================================================================================================================
//----DETERMINANT
//======================================================================================================================

    template<typename T> constexpr T determinant(const mat2_t <T> &_m)
    {
        return (_m.r0.x * _m.r1.y) - (_m.r0.y * _m.r1.x);
    }//()

    template<typename T> constexpr T determinant(const mat3_t<T> &_m)
    {
        return _m.e[0] * (_m.e[4] * _m.e[8] - _m.e[5] * _m.e[7]) -
               _m.e[1] * (_m.e[3] * _m.e[8] - _m.e[5] * _m.e[6]) +
               _m.e[2] * (_m.e[3] * _m.e[7] - _m.e[4] * _m.e[6]);
    }//()

    template<typename T> constexpr T determinant(const mat4_t<T> &_m){
        return _m.r0.x * cofactor_r0x(_m) -
               _m.r0.y * cofactor_r0y(_m) +
               _m.r0.z * cofactor_r0z(_m) -
               _m.r0.w * cofactor_r0w(_m);
    }//()




//======================================================================================================================
//----INVERSE
//======================================================================================================================

    template<typename T> constexpr mat2_t<T> inverse(const mat2_t<T> &_m)
    {
        T d = T(1) / determinant(_m);
        return mat2_t<T>{_m.r1.y  *  d, _m.r0.y  * -d,
                         _m.r1.x  * -d, _m.r0.x  *  d};//<
    }//()


    template<typename T> constexpr mat4_t<T> inverse(const mat4_t<T> &_m)
    {
        T rd  = T(1) / determinant(_m);

        vec3_t<T> r0_yzw = _m.r0.yzw;
        vec3_t<T> r0_xzw = _m.r0.xzw;
        vec3_t<T> r0_xyw = _m.r0.xyw;
        vec3_t<T> r0_xyz = _m.r0.xyz;

        //----row 0
        vec3_t<T> r0x = _m.r1.yzw * C_TMP_0;
        vec3_t<T> r0y = _m.r1.xzw * C_TMP_1;
        vec3_t<T> r0z = _m.r1.xyw * C_TMP_2;
        vec3_t<T> r0w = _m.r1.xyz * C_TMP_3;
        //----row 1
        vec3_t<T> r1x = r0_yzw * C_TMP_0;
        vec3_t<T> r1y = r0_xzw * C_TMP_1;
        vec3_t<T> r1z = r0_xyw * C_TMP_2;
        vec3_t<T> r1w = r0_xyz * C_TMP_3;
        //----row 2
        vec3_t<T> r2x = r0_yzw * (_m.r1.zyy * _m.r3.wwz - _m.r1.wwz * _m.r3.zyy);
        vec3_t<T> r2y = r0_xzw * (_m.r1.zxx * _m.r3.wwz - _m.r1.wwz * _m.r3.zxx);
        vec3_t<T> r2z = r0_xyw * (_m.r1.yxx * _m.r3.wwy - _m.r1.wwy * _m.r3.yxx);
        vec3_t<T> r2w = r0_xyz * (_m.r1.yxx * _m.r3.zzy - _m.r1.zzy * _m.r3.yxx);
        //----row 3
        vec3_t<T> r3x = r0_yzw * (_m.r1.zyy * _m.r2.wwz - _m.r1.wwz * _m.r2.zyy);
        vec3_t<T> r3y = r0_xzw * (_m.r1.zxx * _m.r2.wwz - _m.r1.wwz * _m.r2.zxx);
        vec3_t<T> r3z = r0_xyw * (_m.r1.yxx * _m.r2.wwy - _m.r1.wwy * _m.r2.yxx);
        vec3_t<T> r3w = r0_xyz * (_m.r1.yxx * _m.r2.zzy - _m.r1.zzy * _m.r2.yxx);


        return mat4_t<T>{
            (r0x.x - r0x.y + r0x.z) *  rd, (r1x.x - r1x.y + r1x.z) * -rd, (r2x.x - r2x.y + r2x.z) *  rd, (r3x.x - r3x.y + r3x.z) * -rd,
            (r0y.x - r0y.y + r0y.z) * -rd, (r1y.x - r1y.y + r1y.z) *  rd, (r2y.x - r2y.y + r2y.z) * -rd, (r3y.x - r3y.y + r3y.z) *  rd,
            (r0z.x - r0z.y + r0z.z) *  rd, (r1z.x - r1z.y + r1z.z) * -rd, (r2z.x - r2z.y + r2z.z) *  rd, (r3z.x - r3z.y + r3z.z) * -rd,
            (r0w.x - r0w.y + r0w.z) * -rd, (r1w.x - r1w.y + r1w.z) *  rd, (r2w.x - r2w.y + r2w.z) * -rd, (r3w.x - r3w.y + r3w.z) *  rd
        };//<
    }//()

#undef C_TMP_0
#undef C_TMP_1
#undef C_TMP_2
#undef C_TMP_3


    template<typename T> constexpr mat2_t<T> operator /(const mat2_t<T> &_a, const mat2_t<T> &_b)
    {
        return _a * inverse(_b);
    }//()
    template<typename T> constexpr mat2_t<T>& operator /=(mat2_t<T> &_a, const mat2_t<T> &_b)
    {
        _a = _a * inverse(_b);
        return _a;
    }//()
    template<typename T> constexpr mat4_t<T> operator /(const mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        return _a * inverse(_b);
    }//()
    template<typename T> constexpr mat4_t<T>& operator /=(mat4_t<T> &_a, const mat4_t<T> &_b)
    {
        _a = _a * inverse(_b);
        return _a;
    }//()




//======================================================================================================================
//----TRACE
//======================================================================================================================

    template<typename T> constexpr T trace(const mat2_t<T> &_m)
    {
        return _m.r0.x + _m.r1.y;
    }//()

    template<typename T> constexpr T trace(const mat3_t<T> &_m)
    {
        return _m.e[0] + _m.e[4] + _m.e[8];
    }//()

    template<typename T> constexpr T trace(const mat4_t<T> &_m)
    {
        return _m.r0.x + _m.r1.y + _m.r2.z + _m.r3.w;
    }//()




//======================================================================================================================
//----TRANSLATION MATRIX
//======================================================================================================================

    template<typename T> constexpr mat4_t<T> translation(T x, T y, T z)
    {
        return mat4_t<T>{
            T(1), T(0), T(0), T(0),
            T(0), T(1), T(0), T(0),
            T(0), T(0), T(1), T(0),
               x,    y,    z, T(1),
        };//<
    }//()

    template<typename T> constexpr mat4_t<T> translation(vec3_t<T> _v)
    {
        return translation(_v.x, _v.y, _v.z);
    }//()




//======================================================================================================================
//----SCALE MATRIX
//======================================================================================================================

    template<typename T> constexpr mat4_t<T> scale(T x, T y, T z)
    {
        return mat4_t<T>{
               x, T(0), T(0), T(0),
            T(0),    y, T(0), T(0),
            T(0), T(0),    z, T(0),
            T(0), T(0), T(0), T(1),
        };//<
    }//()

    template<typename T> constexpr mat4_t<T> scale(vec3_t<T> _v)
    {
        return scale(_v.x, _v.y, _v.z);
    }//()




//======================================================================================================================
//----ROTATTION MATRICES  (counterclockwise, right handed)
//======================================================================================================================

    //===============================
    //----ROTATION 2D
    //===============================

    template<typename T> constexpr mat2_t<T> mat2d_rotation_rad(T angle)
    {
        T s = eml::sin(angle);
        T c = eml::cos(angle);
        return mat2_t<T>{c, s, -s, c};
    }//()

    template<typename T> constexpr mat2_t<T> mat2d_rotation_deg(T angle)
    {
        return mat2d_rotation_rad(deg_to_rad(angle));
    }//()


    //===============================
    //----ROTATION ARAOUND X AXIS
    //===============================
    template<typename T> constexpr mat4_t<T> mat_rotation_x_rad(T angle)
    {
        T s = eml::sin(angle);
        T c = eml::cos(angle);
        return  mat4_t<T>{T(1), T(0),  T(0),  T(0),
                          T(0),   c,      s,  T(0),
                          T(0),   -s,    c,   T(0),
                          T(0), T(0),  T(0),  T(1)};//<
    }//()
    template<typename T> constexpr mat4_t<T> mat_rotation_x_deg(T angle)
    {
        return mat_rotation_x_rad(deg_to_rad(angle));
    }//()


    //===============================
    //----ROTATION ARAOUND Y AXIS
    //===============================
    template<typename T> constexpr mat4_t<T> mat_rotation_y_rad(T angle)
    {
        T s = eml::sin(angle);
        T c = eml::cos(angle);
        return  mat4_t<T>{   c,  T(0),   -s, T(0),
                          T(0),  T(1), T(0), T(0),
                             s,  T(0),   c,  T(0),
                           T(0), T(0), T(0), T(1)};//<
    }//()

    template<typename T> constexpr mat4_t<T> mat_rotation_y_deg(T angle)
    {
        return mat_rotation_y_rad(deg_to_rad(angle));
    }//()


    //===============================
    //----ROTATION ARAOUND Z AXIS
    //===============================
    template<typename T> constexpr mat4_t<T> mat_rotation_z_rad(T angle)
    {
        T s = eml::sin(angle);
        T c = eml::cos(angle);
        return mat4_t<T>{  c,    s, T(0), T(0),
                          -s,    c, T(0), T(0),
                        T(0), T(0), T(1), T(0),
                        T(0), T(0), T(0), T(1)};//<
    }//()

    template<typename T> constexpr mat4_t<T> mat_rotation_z_deg (T angle)
    {
        return mat_rotation_z_rad(deg_to_rad(angle));
    }//()


    //=======================================
    //----ROTATION ARAOUND ARBITRARY AXIS
    //=======================================

    template<typename T> constexpr mat4_t<T> mat_rotation_rad(vec3_t<T> _axis, T angle)
    {
        T s = eml::sin(angle);
        T c = eml::cos(angle);
        T t = T(1) - c;

        vec3_t<T> a = normalize(_axis);
        T x = a.x;
        T y = a.y;
        T z = a.z;

        return mat4_t<T>{
            t * x * x + c,      t * x * y + s * z,  t * x * z - s * y,  T(0),
            t * x * y - s * z,  t * y * y + c,      t * y * z + s * x,  T(0),
            t * x * z + s * y,  t * y * z - s * x,  t * z * z + c,      T(0),
            T(0),               T(0),               T(0),               T(1)
        };//<
    }//()

    template<typename T> constexpr mat4_t<T> mat_rotation_deg(vec3_t<T> _axis, T angle)
    {
        return mat_rotation_rad(_axis, deg_to_rad(angle));
    }//()




//======================================================================================================================
//----YAW PITCH ROLL  (roll around z first, then pitch around x, then yaw around y)
//======================================================================================================================

    template<typename T> constexpr mat4_t<T> mat_yaw_pitch_roll_rad(T yaw, T pitch, T roll)
    {
        return mat_rotation_y_rad(yaw) * mat_rotation_x_rad(pitch) * mat_rotation_z_rad(roll);
    }//()

    template<typename T> constexpr mat4_t<T> mat_yaw_pitch_roll_deg(T yaw, T pitch, T roll)
    {
        return mat_yaw_pitch_roll_rad(deg_to_rad(yaw), deg_to_rad(pitch), deg_to_rad(roll));
    }//()




//======================================================================================================================
//----LOOK AT VIEW MATRIX
//======================================================================================================================

    template<typename T> constexpr mat4_t<T> mat_lookat(vec3_t<T> _position,
                                                        vec3_t<T> _target,
                                                        vec3_t<T> _up)
    {
        vec3_t<T> f = normalize(_target - _position);
        vec3_t<T> s = normalize(cross(f, _up));
        vec3_t<T> u = cross(s, f);

        return mat4_t<T>{
                            s.x,                 u.x,               -f.x,        T(0),
                            s.y,                 u.y,               -f.y,        T(0),
                            s.z,                 u.z,               -f.z,        T(0),
                -dot(s,_position),   -dot(u,_position),   dot(f,_position),      T(1)
        };//<
    }//()




//======================================================================================================================
//----PROJECTION MATRIX  (OpenGL convention: right handed, depth in [-1, 1])
//======================================================================================================================

    //----[ortographic]
    template<typename T> constexpr mat4_t<T> ortho(T left, T right, T bottom, T top, T z_near, T z_far)
    {
        return mat4_t<T>{
                       T(2) / (right - left),                            T(0),                                 T(0),    T(0),
                                        T(0),           T(2) / (top - bottom),                                 T(0),    T(0),
                                        T(0),                            T(0),             T(-2) / (z_far - z_near),    T(0),
            -(left + right) / (right - left), -(top + bottom) / (top - bottom), -(z_far + z_near) / (z_far - z_near),    T(1)
        };//<
    }//()

    template<typename T> constexpr mat4_t<T> ortho(T left, T right, T bottom, T top)
    {
        return ortho(left, right, bottom, top, T(-1), T(1));
    }//()



    //----[perspective]  fov in degrees
    template<typename T> constexpr mat4_t<T> perspective(T fov, T aspect, T z_near, T z_far)
    {
        T fovRad = deg_to_rad<T>(fov);
        T invRange = T(1) / eml::tan(fovRad * T(0.5));
        T fn = (z_far - z_near);


        T sX = invRange / aspect;
        T sY = invRange;
        T sZ = -(z_far + z_near) / fn;
        T pZ = -(T(2) * z_far * z_near) / fn;

        return mat4_t<T>{ sX, T(0), T(0), T(0),
                        T(0),   sY, T(0), T(0),
                        T(0), T(0),   sZ, -T(1),
                        T(0), T(0),   pZ,  T(0)};//<
    }//()



    //----[projection]  as perspective, but fov in radians
    template<typename T> constexpr mat4_t<T> projection(T fov, T aspect, T z_near, T z_far)
    {
        return perspective(rad_to_deg(fov), aspect, z_near, z_far);
    }//()



    //----[unprojection]  _win = (x, y, depth in [0, 1]) in window coordinates, _rectView = (x, y, width, height)
    template<typename T> constexpr vec3_t<T> unproject(const mat4_t<T> &_proj,
                                                       const mat4_t<T> &_view,
                                                       const vec4_t<T> &_rectView,
                                                       const vec3_t<T> &_win)
    {
        mat4_t<T> pv_world = inverse(_proj * _view);

        T x = (_win.x - _rectView.x) / _rectView.z;
        T y = (_win.y - _rectView.y) / _rectView.w;
        T z = _win.z;

        vec4_t<T> ndc{x, y, z, T(1)};
        ndc = (ndc * T(2)) - T(1);

        vec4_t<T> world = pv_world * ndc;
        world = world / world.w;

        return world.xyz;
    }//()




//======================================================================================================================
//----COMPOSE AND DECOMPOSE AFFINE TRANSFORM MATRIX
//======================================================================================================================

    template<typename T> constexpr void mat_compose(mat4_t<T> &_mat,
                                                    const quat_t<T> &_rotation,
                                                    vec3_t<T> _translation,
                                                    vec3_t<T> _scale)
    {
        _mat = to_mat4(_rotation);
        _mat.r0 *= _scale.x;
        _mat.r1 *= _scale.y;
        _mat.r2 *= _scale.z;
        _mat.r3 = vec4_t<T>{_translation.x, _translation.y, _translation.z, T(1)};
    }//()

    // r0, r1, r2 are the columns of the 3x3 part, r3 the translation
    template<typename T> constexpr void mat_decompose(vec3_t<T> r0,
                                                      vec3_t<T> r1,
                                                      vec3_t<T> r2,
                                                      vec3_t<T> r3,
                                                      quat_t<T> &_rotation,
                                                      vec3_t<T> &_translation,
                                                      vec3_t<T> &_scale,
                                                      vec3_t<T> &_skew)
    {
        // TRANSLATION
        _translation = r3;

        // raw 0
        T r0Length = length(r0);
        r0 /=  r0Length;


        // compute shear factor
        T skewZ = dot(r0, r1);
        r1 += (r0 * (-skewZ));


        // raw 1
        T r1Length = length(r1);
        r1 /= r1Length;
        skewZ /= r1Length;


        // compute shear factor
        T skewY = dot(r0, r2);
        r2 += (r0 * (-skewY));
        T skewX = dot(r1, r2);
        r2 += (r1 * (-skewX));


        // raw 2
        T r2Length = length(r2);
        r2 /= r2Length;
        skewY /= r2Length;
        skewX /= r2Length;


        // SCALE
        _scale = vec3_t<T>{r0Length, r1Length, r2Length};

        // SKEW
        _skew = vec3_t<T>{skewX, skewY, skewZ};


        // the determinant is -1: there is a reflection
        if(eml::isless(dot(r0, cross(r1, r2)), T(0))){
            _scale *= T(-1);
            r0     *= T(-1);
            r1     *= T(-1);
            r2     *= T(-1);
        }//-


        // ROTATION
        // http://www.euclideanspace.com/maths/geometry/rotations/conversions/matrixToQuaternion/
        // (mIJ here is column I, row J)
        T m00 = r0.x;   T m01 = r0.y;   T m02 = r0.z;
        T m10 = r1.x;   T m11 = r1.y;   T m12 = r1.z;
        T m20 = r2.x;   T m21 = r2.y;   T m22 = r2.z;


        T tmpX = m00 - m11 - m22;
        T tmpY = m11 - m00 - m22;
        T tmpZ = m22 - m00 - m11;
        T tmpW = m00 + m11 + m22;


        int32_t index = 0;
        T tmp = tmpW;
        if(tmpX > tmp)
        {
            tmp = tmpX;
            index = 1;
        }
        if(tmpY > tmp)
        {
            tmp = tmpY;
            index = 2;
        }
        if(tmpZ > tmp)
        {
            tmp = tmpZ;
            index = 3;
        }

        T maxVal = eml::sqrt(tmp + T(1)) * T(0.5);
        T mult = T(0.25) / maxVal;


        if(index == 0){
            _rotation =  quat_t<T>{maxVal,
                                   (m12 - m21) * mult,
                                   (m20 - m02) * mult,
                                   (m01 - m10) * mult};
        }//-
        else if(index == 1){
            _rotation =   quat_t<T>{(m12 - m21) * mult,
                                    maxVal,
                                    (m01 + m10) * mult,
                                    (m20 + m02) * mult};
        }//-
        else if(index == 2){
            _rotation =   quat_t<T>{(m20 - m02) * mult,
                                    (m01 + m10) * mult,
                                    maxVal,
                                    (m12 + m21) * mult};
        }//-
        else{
            _rotation =   quat_t<T>{(m01 - m10) * mult,
                                    (m20 + m02) * mult,
                                    (m12 + m21) * mult,
                                    maxVal};
        }//-
    }//()


    // _mat is a column-major 4x4 matrix
    template<typename T> constexpr void mat_decompose(const T _mat[16],
                                                      quat_t<T> &_rotation,
                                                      vec3_t<T> &_translation,
                                                      vec3_t<T> &_scale,
                                                      vec3_t<T> &_skew)
    {
        vec3_t<T> r0 = {_mat[0],  _mat[1],   _mat[2]};
        vec3_t<T> r1 = {_mat[4],  _mat[5],   _mat[6]};
        vec3_t<T> r2 = {_mat[8],  _mat[9],   _mat[10]};
        vec3_t<T> r3 = {_mat[12], _mat[13],  _mat[14]};
        mat_decompose(r0, r1, r2, r3, _rotation, _translation, _scale, _skew);
    }//()

    template<typename T> constexpr void mat_decompose(const mat4_t<T> &_mat,
                                                      quat_t<T> &_rotation,
                                                      vec3_t<T> &_translation,
                                                      vec3_t<T> &_scale,
                                                      vec3_t<T> &_skew)
    {
        mat_decompose<T>(_mat.r0.xyz, _mat.r1.xyz, _mat.r2.xyz, _mat.r3.xyz, _rotation, _translation, _scale, _skew);
    }//()




//======================================================================================================================
//----SYMMETRIC SCHUR DECOMPOSITION 2x2  (for the Jacobi method, returns {sin, cos})
//======================================================================================================================

    template<typename T> constexpr vec2_t<T> mat_shur_decomposition(const mat3_t<T> &_m, uint32_t p, uint32_t q)
    {
        T s = T(0);
        T c = T(1);

        T apq = _m.at(p, q);
        if(isgreater(eml::abs(apq), T(0.0001))){
            T r = (_m.at(q, q) - _m.at(p, p)) / (T(2) * apq);

            T t = isgreaterequal(r, T(0)) ?
                    T(1) / ( r + eml::sqrt(T(1) + r * r)) :
                   -T(1) / (-r + eml::sqrt(T(1) + r * r));

            c = T(1) / eml::sqrt(T(1) + t * t);
            s = t * c;
        }//-

        return vec2_t<T>{s, c};
    }//()




//======================================================================================================================
//----COVARIANCE MATRIX
//======================================================================================================================

    template<typename T> constexpr mat3_t<T> mat_covariance(const vec3_t<T> *_vertices, size_t count)
    {
        T div = T(1) / T(count);

        vec3_t<T> mean{};
        for(size_t i = 0; i < count; ++i)
            mean += _vertices[i];
        mean *= div;

        vec3_t<T> d{};  // xx, yy, zz
        vec3_t<T> m{};  // xy, xz, yz
        for(size_t i = 0; i < count; ++i){
            vec3_t<T> p = _vertices[i] - mean;
            d += p * p;
            m += p.xxy * p.yzz;
        }//-
        d *= div;
        m *= div;

        return  mat3_t<T>{
                d.x, m.x, m.y,
                m.x, d.y, m.z,
                m.y, m.z, d.z
        };//<
    }//()




//======================================================================================================================
//----JACOBI  (eigen decomposition of a symmetric 3x3 matrix)
//
// _a becomes (almost) diagonal: the diagonal holds the eigen values
// _v receives the eigen vectors as columns
//======================================================================================================================

    template<typename T> constexpr void mat_jacobi(mat3_t<T> &_a, mat3_t<T> &_v, size_t maxIterations)
    {
        _v = mat3_identity<T>();
        T prevOffDiagonal = T(0);

        for(size_t n = 0; n < maxIterations; ++n) {

            // find the largest off-diagonal absolute element a[p][q]
            uint32_t p = 0;
            uint32_t q = 1;
            for(uint32_t i = 0; i < 3; ++i){
                for(uint32_t j = 0; j < 3; ++j){
                    if(i == j)
                        continue;
                    if(isgreater(eml::abs(_a.at(i, j)), eml::abs(_a.at(p, q)))){
                        p = i;
                        q = j;
                    }//----
                }//---
            }//--

            vec2_t<T> sc = mat_shur_decomposition(_a, p, q);

            //----jacobi rotation
            mat3_t<T> jb = mat3_identity<T>();
            jb.at(p, p) =  sc.y;
            jb.at(p, q) =  sc.x;
            jb.at(q, p) = -sc.x;
            jb.at(q, q) =  sc.y;

            _v = _v * jb;
            _a = (transpose(jb) * _a) * jb;

            T offDiagonal = T(0);
            for(uint32_t i = 0; i < 3; ++i){
                for(uint32_t j = 0; j < 3; ++j){
                    if(i != j)
                        offDiagonal += _a.at(i, j) * _a.at(i, j);
                }//---
            }//--

            if(n > 2 && isgreaterequal(offDiagonal, prevOffDiagonal))
                return;
            prevOffDiagonal = offDiagonal;
        }//-
    }//()




//======================================================================================================================
//----CRAMER SOLVER  (solves _coef * x = _res, _coef is row-major)
//======================================================================================================================

    template<typename T> constexpr vec3_t<T> mat_cramer_solver(const mat3_t<T> &_coef, vec3_t<T> _res)
    {
        T det = determinant(_coef);
        if(eml::isequal(det, T(0)))
            return vec3_t<T>{};
        det = T(1) / det;

        mat3_t<T> dx = _coef;
        mat3_t<T> dy = _coef;
        mat3_t<T> dz = _coef;

        for(uint32_t r = 0; r < 3; ++r){
            dx.at(r, 0) = _res[r];
            dy.at(r, 1) = _res[r];
            dz.at(r, 2) = _res[r];
        }//-

        return vec3_t<T>{
                determinant(dx) * det,
                determinant(dy) * det,
                determinant(dz) * det
        };//<
    }//()




//======================================================================================================================
//----EIGEN VECTOR  (the principal axis of a set of points)
//======================================================================================================================

    template<typename T> constexpr vec3_t<T> mat_eigen_vector(const vec3_t<T> *_vertices, size_t count, size_t iterations)
    {
        mat3_t<T> cv = mat_covariance(_vertices, count);
        mat3_t<T> ev;
        mat_jacobi(cv, ev, iterations);

        // the eigen vector of the largest eigen value
        uint32_t maxC = 0;
        T maxE = eml::abs(cv.at(0, 0));
        for(uint32_t i = 1; i < 3; ++i){
            T crnt = eml::abs(cv.at(i, i));
            if(eml::isgreater(crnt, maxE)){
                maxE = crnt;
                maxC = i;
            }//--
        }//-

        return vec3_t<T>{ ev.at(0, maxC),
                          ev.at(1, maxC),
                          ev.at(2, maxC) };//<
    }//()




}//{}

#endif //EDERA_MATH_MAT_H
