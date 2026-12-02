//
// Created by Fabio Gagliardi on 3/3/2017.
//

#ifndef EDERA_MATH_QUAT_H
#define EDERA_MATH_QUAT_H

#include "r4_types.h"
#include "vec.h"
#include "eml/common_math.h"

namespace eml{



//======================================================================================================================
//----DOT
//======================================================================================================================

    template<typename T> constexpr T dot(const quat_t<T> &_a, const quat_t<T> &_b)
    {
        return dot(_a.e, _b.e);
    }//()




//======================================================================================================================
//----LENGTH
//======================================================================================================================

    template<typename T> constexpr T length(const quat_t<T> &_q)
    {
        return eml::sqrt(dot(_q.e, _q.e));
    }//()

    template<typename T> constexpr T length_sq(const quat_t<T> &_q)
    {
        return dot(_q.e, _q.e);
    }//()




//======================================================================================================================
//----COMMONS
//======================================================================================================================

    template<typename T> constexpr quat_t<T>& operator +=(quat_t<T> &_a, const quat_t<T> &_b)
    {
        _a.e += _b.e;
        return _a;
    }//()
    template<typename T> constexpr quat_t<T>& operator -=(quat_t<T> &_a, const quat_t<T> &_b)
    {
        _a.e -= _b.e;
        return _a;
    }//()
    template<typename T> constexpr quat_t<T>& operator *=(quat_t<T> &_a, T t)
    {
        _a.e *= t;
        return _a;
    }//()
    template<typename T> constexpr quat_t<T>& operator /=(quat_t<T> &_a, T t)
    {
        _a.e /= t;
        return _a;
    }//()


    template<typename T> constexpr quat_t<T> operator +(const quat_t<T> &_a, const quat_t<T> &_b)
    {
        return quat_t<T>{_a.e + _b.e};
    }//()
    template<typename T> constexpr quat_t<T> operator -(const quat_t<T> &_a, const quat_t<T> &_b)
    {
        return quat_t<T>{_a.e - _b.e};
    }//()
    template<typename T> constexpr quat_t<T> operator -(const quat_t<T> &_q)
    {
        return quat_t<T>{-_q.e};
    }//()
    template<typename T> constexpr quat_t<T> operator *(const quat_t<T> &_a, T t)
    {
        return quat_t<T>{_a.e * t};
    }//()
    template<typename T> constexpr quat_t<T> operator *(T t, const quat_t<T> &_a)
    {
        return quat_t<T>{_a.e * t};
    }//()
    template<typename T> constexpr quat_t<T> operator /(const quat_t<T> &_q, T t)
    {
        return quat_t<T>{_q.e / t};
    }//()

    // Hamilton product: the rotation _b is applied first, then _a
    template<typename T> constexpr quat_t<T> operator *(const quat_t<T> &_a, const quat_t<T> &_b)
    {
        return quat_t<T>{
            _a.w * _b.w - _a.x * _b.x - _a.y * _b.y - _a.z * _b.z,
            _a.w * _b.x + _a.x * _b.w + _a.y * _b.z - _a.z * _b.y,
            _a.w * _b.y - _a.x * _b.z + _a.y * _b.w + _a.z * _b.x,
            _a.w * _b.z + _a.x * _b.y - _a.y * _b.x + _a.z * _b.w
        };//<
    }//()
    template<typename T> constexpr quat_t<T>& operator *=(quat_t<T> &_a, const quat_t<T> &_b)
    {
        _a = _a * _b;
        return _a;
    }//()

    // rotates the vector (the quaternion must be normalized)
    // https://blog.molecular-matters.com/2013/05/24/a-faster-quaternion-vector-multiplication/
    template<typename T> constexpr vec3_t<T> operator *(const quat_t<T> &_q, vec3_t<T> _v)
    {
        vec3_t<T> qv = _q.e.yzw;
        vec3_t<T> c1 = cross(qv, _v);
        vec3_t<T> c2 = cross(qv, c1);
        return _v + ((c1 * _q.w) + c2) * T(2);
    }//()




//======================================================================================================================
//----DISTANCE
//======================================================================================================================

    template<typename T> constexpr T distance(const quat_t<T> &_a, const quat_t<T> &_b)
    {
        return length(_b - _a);
    }//()

    template<typename T> constexpr T distance_sq(const quat_t<T> &_a, const quat_t<T> &_b)
    {
        return length_sq(_b - _a);
    }//()




//======================================================================================================================
//----NORMALIZE
//======================================================================================================================

    template<typename T> constexpr  quat_t<T> normalize(const quat_t<T> &_q)
    {
        return quat_t<T>{_q.e / length(_q)};
    }//()




//======================================================================================================================
//----CONJUGATE
//======================================================================================================================

    template<typename T> constexpr quat_t<T> conjugate(const quat_t<T> &_q)
    {
        return quat_t<T>{_q.w, -_q.x, -_q.y, -_q.z};
    }//()




//======================================================================================================================
//----INVERSE
//======================================================================================================================

    template<typename T> constexpr quat_t<T> inverse(const quat_t<T> &_q)
    {
        quat_t<T> c = conjugate(_q);
        c.e /= dot(_q,_q);
        return c;
    }//()


    template<typename T> constexpr quat_t<T> operator /(const quat_t<T> &_a, const quat_t<T> &_b)
    {
        return _a * inverse(_b);
    }//()
    template<typename T> constexpr quat_t<T>& operator /=( quat_t<T> &_a, const  quat_t<T> &_b)
    {
        _a = _a * inverse(_b);
        return _a;
    }//()




//======================================================================================================================
//----COMPARE
//======================================================================================================================

    // component by component, with a small tolerance
    template<typename T> constexpr bool operator ==(const quat_t<T> &_a, const quat_t<T> &_b)
    {
        return almost_equal(_a.e, _b.e, T(0.000001));
    }//()

    template<typename T> constexpr bool operator !=(const quat_t<T> &_a, const quat_t<T> &_b)
    {
        return !(_a == _b);
    }//()

    // true when the two (normalized) quaternions describe the same rotation: q and -q are the same rotation
    template<typename T> constexpr bool same_rotation(const quat_t<T> &_a, const quat_t<T> &_b, T t = T(0.000001))
    {
        return eml::abs(eml::abs(dot(normalize(_a), normalize(_b))) - T(1)) < t;
    }//()




//======================================================================================================================
//----QUATERNION FROM AXIS
//======================================================================================================================

    template<typename T> constexpr quat_t<T> quaternion_from_axis_rad(vec3_t<T> _axis, T angle)
    {
        T theta = angle * T(0.5);
        T s = eml::sin(theta);
        T c = eml::cos(theta);

        vec3_t<T> axis = normalize(_axis) * s;
        return quat_t<T>{c, axis.x, axis.y, axis.z};
    }//()

    template<typename T> constexpr quat_t<T> quaternion_from_axis_deg(vec3_t<T> _axis, T angle)
    {
        return quaternion_from_axis_rad(_axis, deg_to_rad(angle));
    }//()




//======================================================================================================================
//----QUATERNION FROM EULER ANGLES  (rotation x first, then y, then z: q = qz * qy * qx)
//======================================================================================================================

    template<typename T> constexpr quat_t<T> quaternion_from_euler_rad(T x, T y, T z)
    {
        T a_x = x * T(0.5);
        T a_y = y * T(0.5);
        T a_z = z * T(0.5);

        T c_x = eml::cos(a_x);
        T c_y = eml::cos(a_y);
        T c_z = eml::cos(a_z);

        T s_x = eml::sin(a_x);
        T s_y = eml::sin(a_y);
        T s_z = eml::sin(a_z);

        vec4_t<T> a = {c_x, s_x, c_x, c_x};
        vec4_t<T> b = {c_y, c_y, s_y, c_y};
        vec4_t<T> c = {c_z, c_z, c_z, s_z};

        vec4_t<T> d = {s_x, -c_x, s_x, -s_x};
        vec4_t<T> e = {s_y,  s_y, c_y,  s_y};
        vec4_t<T> f = {s_z,  s_z, s_z,  c_z};

        return quat_t<T>{(a * b * c) + (d * e * f)};
    }//()


    template<typename T> constexpr quat_t<T> quaternion_from_euler_deg(T x, T y, T z)
    {
        return quaternion_from_euler_rad(deg_to_rad(x), deg_to_rad(y), deg_to_rad(z));
    }//()




//======================================================================================================================
//----QUATERNION FROM ANGLE BETWEEN  (the shortest rotation from _start to _end)
//======================================================================================================================

    template<typename T> constexpr quat_t<T> quaternion_from_angle_between(vec3_t<T> _start, vec3_t<T> _end)
    {
        vec3_t<T> start = normalize(_start);
        vec3_t<T> end   = normalize(_end);
        T d = dot(start, end);

        if (eml::isgreaterequal(d, T(1) - T(0.000001))){
            return quat_t<T> {};
        }//-

        if (eml::islessequal(d, T(-1) + T(0.000001))){
            // opposite vectors: 180 degrees around any axis perpendicular to start
            vec3_t<T> ortho{1,0,0};
            if(eml::isless(eml::abs(start.y), eml::abs(start.x)))
                ortho = vec3_t<T>{0, 1, 0};
            if(eml::isless(eml::abs(start.z), eml::abs(start.y)) &&
               eml::isless(eml::abs(start.z), eml::abs(start.x)))
                ortho = vec3_t<T>{0, 0, 1};

            vec3_t<T> axis = normalize(cross(start, ortho));
            return quat_t<T>{T(0), axis.x, axis.y, axis.z};
        }//-

        vec3_t<T> half = normalize(start + end);
        vec3_t<T> axis = cross(start, half);
        return quat_t<T>{dot(start, half), axis.x, axis.y, axis.z};
    }//()




//======================================================================================================================
//----QUATERNION TO AXIS
//======================================================================================================================

    template<typename T> constexpr  vec3_t<T> get_axis(const  quat_t<T> &_q)
    {
        vec3_t<T> v = _q.e.yzw;
        return normalize(v);
    }//()




//======================================================================================================================
//----QUATERNION TO ANGLE  (radians)
//======================================================================================================================

    template<typename T> constexpr T get_angle(const quat_t<T> &_q){
        return T(2.0) * eml::acos(eml::clamp(_q.w, T(-1), T(1)));
    }//()




//======================================================================================================================
//----QUATERNION TO YAW PITCH ROLL  (degrees: yaw around y, pitch around x, roll around z)
//======================================================================================================================

    template<typename T> constexpr T to_yaw(const quat_t<T> &_q){
        return rad_to_deg(eml::asin(eml::clamp(T(-2) * (_q.x * _q.z - _q.w * _q.y),
                                               T(-1), T(1))));
    }//()

    template<typename T> constexpr T to_pitch(const quat_t<T> &_q){
        return rad_to_deg(eml::atan2(T(2) * (_q.y * _q.z + _q.w * _q.x),
                                     _q.w * _q.w - _q.x * _q.x - _q.y * _q.y + _q.z * _q.z));
    }//()

    template<typename T> constexpr T to_roll(const quat_t<T> &_q){
        return rad_to_deg(eml::atan2(T(2) * (_q.x * _q.y + _q.w * _q.z),
                                     _q.w * _q.w + _q.x * _q.x - _q.y * _q.y - _q.z * _q.z));
    }//()

    // inverse of quaternion_from_euler_deg: returns the angles around x, y, z in degrees
    template<typename T> constexpr vec3_t<T> to_euler(const quat_t<T> &_q){
        return vec3_t<T>{to_pitch(_q), to_yaw(_q), to_roll(_q)};
    }//()




//======================================================================================================================
//----QUATERNION TO MAT4  (the quaternion must be normalized)
//======================================================================================================================

    template<typename T> constexpr mat4_t<T> to_mat4(const quat_t<T> &_q)
    {
        T w = _q.w;
        T x = _q.x;
        T y = _q.y;
        T z = _q.z;

        return mat4_t<T>{
            T(1) - T(2) * (y * y + z * z),  T(2) * (x * y + w * z),         T(2) * (x * z - w * y),         T(0),
            T(2) * (x * y - w * z),         T(1) - T(2) * (x * x + z * z),  T(2) * (y * z + w * x),         T(0),
            T(2) * (x * z + w * y),         T(2) * (y * z - w * x),         T(1) - T(2) * (x * x + y * y),  T(0),
            T(0),                           T(0),                           T(0),                           T(1)
        };//<
    }//()




//======================================================================================================================
//----QUATERNION TO UNIT BASE
//======================================================================================================================

    template<typename T> constexpr vec3_t<T> to_vec_side(const quat_t<T> &_q)
    {
        T qx = _q.x;
        T qy = _q.y;
        T qz = _q.z;
        T qw = _q.w;

        T vx = 1 - 2   * (qy * qy + qz * qz);
        T vy =     2   * (qx * qy + qw * qz);
        T vz =     2   * (qx * qz - qw * qy);

        return normalize(vec3_t<T>{vx, vy, vz});
    }//()

    template<typename T> constexpr vec3_t<T> to_vec_up(const quat_t<T> &_q)
    {
        T qx = _q.x;
        T qy = _q.y;
        T qz = _q.z;
        T qw = _q.w;

        T vx =     2 * (qx * qy - qw * qz);
        T vy = 1 - 2 * (qx * qx + qz * qz);
        T vz =     2 * (qy * qz + qw * qx);

        return normalize(vec3_t<T>{vx, vy, vz});
    }//()

    template<typename T> constexpr vec3_t<T> to_vec_forward(const quat_t<T> &_q)
    {
        T qx = _q.x;
        T qy = _q.y;
        T qz = _q.z;
        T qw = _q.w;

        T vx = 2 *     (qx * qz + qw * qy);
        T vy = 2 *     (qy * qz - qw * qx);
        T vz = 1 - 2 * (qx * qx + qy * qy);

        return normalize(vec3_t<T>{vx, vy, vz});
    }//()




//======================================================================================================================
//----QUATERNION ORIENTATION
//======================================================================================================================

    //===============================
    //----ROTATION ARAOUND X AXIS
    //===============================
    template<typename T> constexpr quat_t<T> rotation_quat_x_rad(T angle)
    {
        T theta = angle * T(0.5);
        return  quat_t<T>{eml::cos(theta), eml::sin(theta), T(0), T(0)};
    }//()

    template<typename T> constexpr quat_t<T> rotation_quat_x_deg(T angle)
    {
        return rotation_quat_x_rad(deg_to_rad(angle));
    }//()


    //===============================
    //----ROTATION ARAOUND Y AXIS
    //===============================
    template<typename T> constexpr quat_t<T> rotation_quat_y_rad(T angle)
    {
        T theta = angle * T(0.5);
        return quat_t<T>{eml::cos(theta), T(0), eml::sin(theta), T(0)};
    }//()

    template<typename T> constexpr quat_t<T> rotation_quat_y_deg(T angle)
    {
        return rotation_quat_y_rad(deg_to_rad(angle));
    }//()


    //===============================
    //----ROTATION ARAOUND Z AXIS
    //===============================
    template<typename T> constexpr quat_t<T> rotation_quat_z_rad(T angle)
    {
        T theta = angle * T(0.5);
        return quat_t<T>{eml::cos(theta), T(0), T(0), eml::sin(theta)};
    }//()

    template<typename T> constexpr quat_t<T> rotation_quat_z_deg(T angle)
    {
        return rotation_quat_z_rad(deg_to_rad(angle));
    }//()


    //=======================================
    //----ROTATION ARAOUND ARBITRARY AXIS
    //=======================================
    template<typename T> constexpr quat_t<T> rotation_quat_rad(vec3_t<T> _axis, T angle)
    {
        return quaternion_from_axis_rad(_axis, angle);
    }//()

    template<typename T> constexpr quat_t<T> rotation_quat_deg(vec3_t<T> _axis, T angle)
    {
        return quaternion_from_axis_rad(_axis, deg_to_rad(angle));
    }//()




}//{}

#endif //EDERA_MATH_QUAT_H
