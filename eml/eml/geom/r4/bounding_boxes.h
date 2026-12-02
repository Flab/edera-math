//
// Created by Fabio Gagliardi on 3/16/2017.
//

#ifndef EDERA_MATH_BOUNDING_BOXES_H
#define EDERA_MATH_BOUNDING_BOXES_H

#include "vec.h"
#include "quat.h"
#include "points.h"
#include "pivot.h"

namespace eml{


//======================================================================================================================
//----AXIS ALIGNED BOUNDING BOX  (position = center, size = half extents)
//======================================================================================================================

    template<typename T>
    struct aabb_t
    {
        using vertices = points_t<T,8>;

    public:
        vec3_t<T> position;
        vec3_t<T> size;



        constexpr aabb_t()
                :position{T(0), T(0), T(0)}
                ,size    {T(1), T(1), T(1)}
        {}//()


        constexpr aabb_t(vec3_t<T> _o, vec3_t<T> _s)
                :position{_o}
                ,size    {_s}
        {}//()


        constexpr aabb_t(const aabb_t &_a)
                :position{_a.position}
                ,size    {_a.size}
        {}//()


        constexpr aabb_t& operator =(const aabb_t &_a)
        {
            position = _a.position;
            size     = _a.size;
            return *this;
        }//()



        //=====================
        //----CREATE
        //=====================

        static constexpr aabb_t create(vec3_t<T> _min, vec3_t<T> _max)
        {
            return aabb_t{(_min + _max) * T(0.5), (_max - _min) * T(0.5)};
        }//()

        static constexpr aabb_t create(const  vec3_t<T> *_vertices, size_t count){
            vec3_t<T> min;
            vec3_t<T> max;
            extreme_points(_vertices, count, min, max);
            return create(min, max);
        }//()

        // _vertices is an array of packed x,y,z values: count is the number of values (3 per point)
        static constexpr aabb_t create(const T *_vertices, size_t count)
        {
            vec3_t<T> min;
            vec3_t<T> max;
            extreme_points(_vertices, count, min, max);
            return create(min, max);
        }//()




        //=====================
        //----GET MIN | MAX
        //=====================

        static constexpr  vec3_t<T> min(const aabb_t &_a)
        {
            vec3_t<T> p1 = _a.position + _a.size;
            vec3_t<T> p2 = _a.position - _a.size;
            return  vec3_t<T>{eml::min(p1.x, p2.x),
                              eml::min(p1.y, p2.y),
                              eml::min(p1.z, p2.z)};//<
        }//()

        static constexpr  vec3_t<T> max(const aabb_t &_a)
        {
            vec3_t<T> p1 = _a.position + _a.size;
            vec3_t<T> p2 = _a.position - _a.size;
            return  vec3_t<T>{eml::max(p1.x, p2.x),
                              eml::max(p1.y, p2.y),
                              eml::max(p1.z, p2.z)};//<
        }//()




        //====================
        //----GET VERTICES
        //====================

        static constexpr uint32_t  down_left_backward {0};
        static constexpr uint32_t  down_left_forward  {1};
        static constexpr uint32_t  down_right_forward {2};
        static constexpr uint32_t  down_right_backward{3};

        static constexpr uint32_t  up_left_backward   {4};
        static constexpr uint32_t  up_left_forward    {5};
        static constexpr uint32_t  up_right_forward   {6};
        static constexpr uint32_t  up_right_backward  {7};


        static  constexpr vertices get_vertices(const aabb_t &_aabb){
            vec3_t<T> vmin = min(_aabb);
            vec3_t<T> vmax = max(_aabb);

            points_t<T,8> vts;
            vts.v[0] = vmin;
            vts.v[1] = vec3_t<T>{vmin.x, vmin.y, vmax.z};
            vts.v[2] = vec3_t<T>{vmax.x, vmin.y, vmax.z};
            vts.v[3] = vec3_t<T>{vmax.x, vmin.y, vmin.z};

            vts.v[4] = vec3_t<T>{vmin.x, vmax.y, vmin.z};
            vts.v[5] = vec3_t<T>{vmin.x, vmax.y, vmax.z};
            vts.v[6] = vmax;
            vts.v[7] = vec3_t<T>{vmax.x, vmax.y, vmin.z};
            return vts;
        }//()
    };//[]




//======================================================================================================================
//----ORIENTED BOUNDIG BOX  (position = center, size = half extents along the orientation axes)
//======================================================================================================================
    template<typename T>
    struct obb_t
    {
    public:
        pivot_t<T> orientation;
        vec3_t<T>  position;
        vec3_t<T>  size;

        constexpr obb_t()
                :orientation{}
                ,position{T(0), T(0), T(0)}
                ,size{T(1), T(1), T(1)}
        {}//()

        constexpr obb_t(const pivot_t<T> &_o, vec3_t<T> _p, vec3_t<T> _s)
                :orientation{_o}
                ,position{_p}
                ,size{_s}
        {}//()

        constexpr obb_t(const obb_t &_o)
                :orientation{_o.orientation}
                ,position   {_o.position}
                ,size       {_o.size}
        {}//()


        constexpr obb_t& operator =(const obb_t &_o){
            orientation = _o.orientation;
            position    = _o.position;
            size        = _o.size;
            return *this;
        }//()




        //==============
        //----CREATE  (an aabb rotated around its center)
        //==============
        static constexpr obb_t create(const aabb_t<T> &_aabb, const quat_t<T> &_orientation)
        {
            obb_t tmp;
            tmp.size          = _aabb.size;
            tmp.position      = _aabb.position;
            tmp.orientation.x = _orientation * tmp.orientation.x;
            tmp.orientation.y = _orientation * tmp.orientation.y;
            tmp.orientation.z = _orientation * tmp.orientation.z;
            return tmp;
        }//()

    };//[]




//======================================================================================================================
//----COMPARE
//======================================================================================================================

    template<typename T> constexpr bool operator ==(const aabb_t<T> &_a, const aabb_t<T> &_b)
    {
        return isequal(_a.position, _b.position) && isequal(_a.size, _b.size);
    }//()

    template<typename T> constexpr bool operator !=(const aabb_t<T> &_a, const aabb_t<T> &_b)
    {
        return !(_a == _b);
    }//()




    template<typename T> constexpr bool operator ==(const obb_t<T> &_a, const obb_t<T> &_b)
    {
        return  (_a.orientation == _b.orientation)   &&
                isequal(_a.position, _b.position)    &&
                isequal(_a.size,     _b.size);
    }//()

    template<typename T> constexpr bool operator !=(const obb_t<T> &_a, const obb_t<T> &_b)
    {
        return !(_a == _b);
    }//()



}//{}

#endif //EDERA_MATH_BOUNDING_BOXES_H
