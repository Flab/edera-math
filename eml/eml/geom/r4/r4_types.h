//
// Created by Fabio Gagliardi on 2/26/2017.
//

#ifndef EDERA_MATH_R4_TYPES_H
#define EDERA_MATH_R4_TYPES_H

#include "eml/config.h"

namespace eml{

//======================================================================================================================
//----VECTORS
//======================================================================================================================

    // note: vec3_t has the size and alignment of vec4_t (16 bytes for float)
    template<typename T> using vec4_t = T __attribute((ext_vector_type(4)));
    template<typename T> using vec3_t = T __attribute((ext_vector_type(3)));
    template<typename T> using vec2_t = T __attribute((ext_vector_type(2)));




//======================================================================================================================
//----MATRICES
//
// mat2_t and mat4_t are column-major: r0, r1, ... are the COLUMNS of the matrix
// (the names are kept for compatibility), so  M * v = v.x * r0 + v.y * r1 + ...
// and the translation of an affine mat4 is r3.
// mat3_t is row-major: e[row * 3 + col]
//======================================================================================================================

    template<typename T>
    struct mat2_t
    {
        union{
            struct{
                vec2_t<T> r0;
                vec2_t<T> r1;
            };//[]
            T e[4];
        };//[]

        constexpr mat2_t()
            : r0{T{0}, T{0}}
            , r1{T{0}, T{0}}
        {}//()
        constexpr mat2_t(T r00, T r01,
                         T r10, T r11)
            : r0{r00, r01}
            , r1{r10, r11}
        {}//()
        constexpr mat2_t(const vec2_t<T> &_r0,
                         const vec2_t<T> &_r1)
            : r0{_r0}
            , r1{_r1}
        {}//()

        constexpr mat2_t(const mat2_t &_m)
        EML_WARNING_IF(this == &_m, "self assignment")
            : r0{_m.r0}
            , r1{_m.r1}
        {}//()

        constexpr mat2_t& operator =(const mat2_t &_m)
        EML_WARNING_IF(this == &_m, "self assignment")
        {
            r0 = _m.r0;
            r1 = _m.r1;
            return *this;
        }//()
    };//[]


    template<typename T>
    struct mat3_t
    {
        T e[9];

        constexpr mat3_t()
            : e{T{0}, T{0}, T{0},
                T{0}, T{0}, T{0},
                T{0}, T{0}, T{0}}
        {}//()
        constexpr mat3_t(T r00, T r01, T r02,
                         T r10, T r11, T r12,
                         T r20, T r21, T r22)
            : e{r00, r01, r02,
                r10, r11, r12,
                r20, r21, r22}
        {}//()


        constexpr mat3_t(const mat3_t &_m)
            : e{_m.e[0], _m.e[1], _m.e[2],
                _m.e[3], _m.e[4], _m.e[5],
                _m.e[6], _m.e[7], _m.e[8]}
        {}//()

        constexpr mat3_t& operator =(const mat3_t &_m){
            for(int i = 0; i < 9; ++i)
                e[i] = _m.e[i];
            return *this;
        }//()

        //----[element at row r, column c]
        constexpr T& at(uint32_t r, uint32_t c)            { return e[r * 3 + c]; }
        constexpr const T& at(uint32_t r, uint32_t c)const { return e[r * 3 + c]; }
    };//[]


    template<typename T>
    struct mat4_t
    {
        union{
            struct{
                vec4_t<T> r0;
                vec4_t<T> r1;
                vec4_t<T> r2;
                vec4_t<T> r3;
            };//[]
            T e[16];
        };//[]


        constexpr mat4_t()
            : r0{T{0}, T{0}, T{0}, T{0}}
            , r1{T{0}, T{0}, T{0}, T{0}}
            , r2{T{0}, T{0}, T{0}, T{0}}
            , r3{T{0}, T{0}, T{0}, T{0}}
        {}//()
        constexpr mat4_t(T r00, T r01, T r02, T r03,
                         T r10, T r11, T r12, T r13,
                         T r20, T r21, T r22, T r23,
                         T r30, T r31, T r32, T r33)
            : r0{r00, r01, r02, r03}
            , r1{r10, r11, r12, r13}
            , r2{r20, r21, r22, r23}
            , r3{r30, r31, r32, r33}
        {}//()
        constexpr mat4_t(const vec4_t<T> &_r0,
                         const vec4_t<T> &_r1,
                         const vec4_t<T> &_r2,
                         const vec4_t<T> &_r3)
            : r0{_r0}
            , r1{_r1}
            , r2{_r2}
            , r3{_r3}
        {}//()

        constexpr mat4_t(const mat4_t &_m)
        EML_WARNING_IF(this == &_m, "self assignment")
            : r0{_m.r0}
            , r1{_m.r1}
            , r2{_m.r2}
            , r3{_m.r3}
        {}//()

        constexpr mat4_t& operator =(const mat4_t &_m)
        EML_WARNING_IF(this == &_m, "self assignment")
        {
            r0 = _m.r0;
            r1 = _m.r1;
            r2 = _m.r2;
            r3 = _m.r3;
            return *this;
        }//()
    };//[]




    //==================================================================================================================
    //----QUATERNION
    //
    // e is laid out as (w, x, y, z): e.x == w, e.y == x, e.z == y, e.w == z
    //==================================================================================================================
    template<typename T>
    struct quat_t
    {
        union{
            struct{
                T w;
                //--
                T x;
                T y;
                T z;
            };//[]
            vec4_t<T> e;
        };//[]

        constexpr quat_t()
            :e{T(1), T(0), T(0), T(0)}
        {}//{}
        constexpr quat_t(T w, T x, T y, T z)
            :e{w, x, y, z}
        {}//{}
        constexpr quat_t(const vec4_t<T> &_v)
            :e{_v}
        {}//()

        constexpr quat_t(const quat_t &_q)
        EML_WARNING_IF(this == &_q, "self assignment")
            :e{_q.e}
        {}//()

        constexpr quat_t& operator =(const quat_t &_q)
        EML_WARNING_IF(this == &_q, "self assignment")
        {
            e = _q.e;
            return *this;
        }//()
    };//[]




    //==================================================================================================================
    //----DUAL QUATERNION  (r + eps * d)
    //==================================================================================================================
    template<typename T>
    struct dual_quat_t
    {
        quat_t<T> r;
        quat_t<T> d;


        //===============
        //----DEFAULT    (identity: r = 1, d = 0)
        //===============
        constexpr explicit dual_quat_t(T rw = 1, T rx = 0, T ry = 0, T rz = 0,
                                       T dw = 0, T dx = 0, T dy = 0, T dz = 0)
            : r{rw, rx, ry, rz}
            , d{dw, dx, dy, dz}
        {}//()

        constexpr dual_quat_t(const quat_t<T> &_r, const quat_t<T> &_d)
            : r{_r}
            , d{_d}
        {}//()

        constexpr dual_quat_t(const dual_quat_t &_dq)
        EML_WARNING_IF(this == &_dq, "self assignment")
            : r{_dq.r}
            , d{_dq.d}
        {}//()

        constexpr dual_quat_t &operator=(const dual_quat_t &_dq)
        EML_WARNING_IF(this == &_dq, "self assignment")
        {
            r = _dq.r;
            d = _dq.d;
            return *this;
        }//()
    };//[]




    //================
    //----POINTERS
    //================
    template<typename T> const T* to_ptr(const vec2_t<T>      &_v) {return reinterpret_cast<const T *>(&_v);}
    template<typename T> const T* to_ptr(const vec3_t<T>      &_v) {return reinterpret_cast<const T *>(&_v);}
    template<typename T> const T* to_ptr(const vec4_t<T>      &_v) {return reinterpret_cast<const T *>(&_v);}
    template<typename T> const T* to_ptr(const mat2_t<T>      &_m) {return reinterpret_cast<const T *>(&_m);}
    template<typename T> const T* to_ptr(const mat3_t<T>      &_m) {return reinterpret_cast<const T *>(&_m);}
    template<typename T> const T* to_ptr(const mat4_t<T>      &_m) {return reinterpret_cast<const T *>(&_m);}
    template<typename T> const T* to_ptr(const quat_t<T>      &_q) {return reinterpret_cast<const T *>(&_q);}
    template<typename T> const T* to_ptr(const dual_quat_t<T> &_q) {return reinterpret_cast<const T *>(&_q);}

}//{}

#endif //EDERA_MATH_R4_TYPES_H
