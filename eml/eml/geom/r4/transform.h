//
// Created by Fabio Gagliardi on 3/29/2017.
//

#ifndef EDERA_MATH_TRANSFORM_H
#define EDERA_MATH_TRANSFORM_H

#include "quat.h"
#include "mat.h"
#include "dual_quat.h"

namespace eml{


    // world = position + rotation * (scale * local)
    // inverse() and combine() are exact only with uniform scale
    template<typename T>
    struct transform_t
    {
        quat_t<T> rotation{T(1), T(0), T(0), T(0)};
        vec3_t<T> position{T(0), T(0), T(0)};
        vec3_t<T> scale   {T(1), T(1), T(1)};


        //===============
        //----DEFAULT
        //===============
        constexpr transform_t()=default;
        constexpr transform_t(const quat_t<T> &_r,
                              const vec3_t<T> &_p,
                              const vec3_t<T> &_s)
                :rotation{_r}
                ,position{_p}
                ,scale   {_s}
        {}//()




        //=========================
        //----COPY CONSTRUCTORS
        //=========================
        constexpr transform_t(const transform_t &_t)
                :rotation{_t.rotation}
                ,position{_t.position}
                ,scale   {_t.scale}
        {}//()


        //=======================
        //----ASSIGN OPERATOR
        //=======================
        constexpr transform_t& operator =(const transform_t &_t)
        EML_WARNING_IF(this == &_t, "self assignment")
        {
            rotation = _t.rotation;
            position = _t.position;
            scale    = _t.scale;
            return *this;
        }//()
    };//[]




//======================================================================================================================
//----TRANSFORM FROM MODEL MATRIX
//======================================================================================================================

    // _m is a column-major 4x4 matrix
    template<typename T> constexpr transform_t<T> transform_from_mat4(const T _m[16])
    {
        transform_t<T> tmp{};
        vec3_t<T>      skw{};
        mat_decompose(_m, tmp.rotation, tmp.position, tmp.scale, skw);
        return tmp;
    }//()

    template<typename T> constexpr transform_t<T> transform_from_mat4(const mat4_t<T> &_m)
    {
        transform_t<T> tmp{};
        vec3_t<T>      skw{};
        mat_decompose(_m, tmp.rotation, tmp.position, tmp.scale, skw);
        return tmp;
    }//()




//======================================================================================================================
//----TRANSFORM FROM DUAL QUATERNION
//======================================================================================================================

    template<typename T> constexpr transform_t<T> transform_from_dual_quaternion(const dual_quat_t<T> &_dq)
    {
        transform_t<T> result{};
        result.rotation = get_rotation(_dq);
        result.position = get_displacement(_dq);
        return result;
    }//()




//======================================================================================================================
//----TO MAT4
//======================================================================================================================
    template<typename T> constexpr mat4_t<T> to_mat4(const transform_t<T> &_t)
    {
        mat4_t<T> m{};
        mat_compose(m, _t.rotation, _t.position, _t.scale);
        return m;
    }//()




//======================================================================================================================
//----TO DUAL QUATERNION  (the scale is lost)
//======================================================================================================================
    template<typename T> constexpr dual_quat_t<T> to_dual_quat(const transform_t<T> &_t)
    {
        return rot_disp_to_dual_quat(_t.rotation, _t.position);
    }//()




//======================================================================================================================
//----INVERSE
//======================================================================================================================

    template<typename T> constexpr transform_t<T> inverse(const transform_t<T> &_t)
    {
        transform_t<T> inv;
        inv.rotation = inverse(_t.rotation);
        inv.scale    = vec3_t<T>{1,1,1} / _t.scale;
        inv.position = inv.scale * (inv.rotation * (-_t.position));
        return inv;
    }//()




//======================================================================================================================
//----COMBINE  (_p is the parent, _c the child: the result applies _c first, then _p)
//======================================================================================================================

    template<typename T> constexpr transform_t<T>  combine(const transform_t<T> &_p, const transform_t<T> &_c)
    {
        transform_t<T> out;
        out.scale    = _p.scale * _c.scale;
        out.rotation = _p.rotation * _c.rotation;
        out.position = _p.position + (_p.rotation * (_p.scale * _c.position));
        return out;
    }//()




//======================================================================================================================
//----TRANSFORM POINT AND VECTOR
//======================================================================================================================

    template<typename T> constexpr vec3_t<T> transform_point(const transform_t<T> &_t, vec3_t<T> _p)
    {
        return _t.position + (_t.rotation * (_t.scale * _p) );
    }//()


    template<typename T> constexpr vec3_t<T> transform_vector(const transform_t<T> &_t,  vec3_t<T> _v)
    {
        return _t.rotation * (_t.scale * _v);
    }//()




//======================================================================================================================
//----COMPARE
//======================================================================================================================

    template<typename T> constexpr bool almost_equal(const transform_t<T> &_a, const transform_t<T> &_b, T t = T(0.000001))
    {
        return almost_equal(_a.position, _b.position, t) &&
               almost_equal(_a.scale,    _b.scale,    t) &&
               almost_equal(_a.rotation.e, _b.rotation.e, t);
    }//()




}//{}

#endif //EDERA_MATH_TRANSFORM_H
