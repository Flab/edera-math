//
// Created by Fabio Gagliardi on 3/7/2017.
//

#ifndef EDERA_MATH_DUAL_QUAT_H
#define EDERA_MATH_DUAL_QUAT_H

#include "r4_types.h"
#include "quat.h"

namespace eml{


//======================================================================================================================
//----CONJUGATE  (quaternion conjugate of both parts: for a unit dual quaternion it is the inverse)
//======================================================================================================================

    template<typename T> constexpr dual_quat_t<T> conjugate(const dual_quat_t<T> &_q)
    {
        return dual_quat_t<T>{conjugate(_q.r), conjugate(_q.d)};
    }//()




//======================================================================================================================
//----COMMONS
//======================================================================================================================

    template<typename T> constexpr dual_quat_t<T> operator +(const dual_quat_t<T> &_a, const dual_quat_t<T> &_b)
    {
        return dual_quat_t<T>{_a.r + _b.r, _a.d + _b.d};
    }//()
    template<typename T> constexpr dual_quat_t<T> operator -(const dual_quat_t<T> &_a, const dual_quat_t<T> &_b)
    {
        return dual_quat_t<T>{_a.r - _b.r, _a.d - _b.d};
    }//()
    template<typename T> constexpr dual_quat_t<T> operator *(const dual_quat_t<T> &_a, T t)
    {
        return dual_quat_t<T>{_a.r * t, _a.d * t};
    }//()
    // (ar + eps ad)(br + eps bd) = ar br + eps (ar bd + ad br): the transformation _b is applied first
    template<typename T> constexpr dual_quat_t<T> operator *(const dual_quat_t<T> &_a, const dual_quat_t<T> &_b)
    {
        return dual_quat_t<T>{_a.r * _b.r, (_a.r * _b.d) + (_a.d * _b.r)};
    }//()


    template<typename T> constexpr dual_quat_t<T>& operator +=(dual_quat_t<T> &_a, const dual_quat_t<T> &_b)
    {
        _a = _a + _b;
        return _a;
    }//()
    template<typename T> constexpr dual_quat_t<T>& operator -=(dual_quat_t<T> &_a, const dual_quat_t<T> &_b)
    {
        _a = _a - _b;
        return _a;
    }//()
    template<typename T> constexpr dual_quat_t<T>& operator *=(dual_quat_t<T> &_a, T t)
    {
        _a = _a * t;
        return _a;
    }//()
    template<typename T> constexpr dual_quat_t<T>& operator *=(dual_quat_t<T> &_a, const dual_quat_t<T> &_b)
    {
        _a = _a * _b;
        return _a;
    }//()




//======================================================================================================================
//----NORMALIZE
//======================================================================================================================

    template<typename T> constexpr dual_quat_t<T> normalize(const dual_quat_t<T> &_q)
    {
        T inv = T(1) / length(_q.r);
        return dual_quat_t<T>{_q.r * inv, _q.d * inv};
    }//()




//======================================================================================================================
//----DUAL QUATERNION FROM ROTATION AND DISPLACEMENT  (rotation first, then displacement)
//======================================================================================================================

    template<typename T> constexpr dual_quat_t<T> rot_disp_to_dual_quat(const quat_t<T> &_rot, const vec3_t<T> &_disp)
    {
        quat_t<T> t{T(0), _disp.x, _disp.y, _disp.z};
        return dual_quat_t<T>{_rot, (t * _rot) * T(0.5)};
    }//()




//======================================================================================================================
//----ROTATION AND DISPLACEMENT OF A DUAL QUATERNION
//======================================================================================================================

    template<typename T> constexpr quat_t<T> get_rotation(const dual_quat_t<T> &_q)
    {
        return normalize(_q.r);
    }//()

    template<typename T> constexpr vec3_t<T> get_displacement(const dual_quat_t<T> &_q)
    {
        // d = 0.5 * t * r  ->  t = 2 * d * conjugate(r) / |r|^2
        quat_t<T> t = (_q.d * conjugate(_q.r)) * (T(2) / length_sq(_q.r));
        return vec3_t<T>{t.x, t.y, t.z};
    }//()




//======================================================================================================================
//----DUAL QUATERNION TO MAT4
//======================================================================================================================

    template<typename T> constexpr mat4_t<T> to_mat4(const dual_quat_t<T> &_q)
    {
        mat4_t<T> m = to_mat4(get_rotation(_q));
        vec3_t<T> t = get_displacement(_q);
        m.r3 = vec4_t<T>{t.x, t.y, t.z, T(1)};
        return m;
    }//()




//======================================================================================================================
//----TRANSFORM POINT
//======================================================================================================================

    template<typename T> constexpr vec3_t<T> operator *(const dual_quat_t<T> &_q, vec3_t<T> _p)
    {
        return (get_rotation(_q) * _p) + get_displacement(_q);
    }//()




}//{}

#endif //EDERA_MATH_DUAL_QUAT_H
