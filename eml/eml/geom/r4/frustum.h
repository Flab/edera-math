//
// Created by Fabio Gagliardi on 3/17/2017.
//

#ifndef EDERA_MATH_FRUSTUM_H
#define EDERA_MATH_FRUSTUM_H

#include "plane.h"
#include "points.h"

namespace eml{


    template<typename T>
    struct frustum_t
    {
        using points = points_t<T, 8>;
    public:
        plane_t<T> planes[6];

        constexpr frustum_t()
                : planes{}
        {}//()

        constexpr frustum_t(const frustum_t &_f)
                : planes{_f.planes[0],
                         _f.planes[1],
                         _f.planes[2],
                         _f.planes[3],
                         _f.planes[4],
                         _f.planes[5]}
        {}//()

        constexpr frustum_t &operator=(const frustum_t &_f)
        {
            for (uint32_t i = 0; i < 6; ++i)
                planes[i] = _f.planes[i];
            return *this;
        }//()




        //===========
        //----GET
        //===========

        constexpr const plane_t<T> &top() const
        { return planes[0]; }

        constexpr const plane_t<T> &bottom() const
        { return planes[1]; }

        constexpr const plane_t<T> &left() const
        { return planes[2]; }

        constexpr const plane_t<T> &right() const
        { return planes[3]; }

        constexpr const plane_t<T> &near() const
        { return planes[4]; }

        constexpr const plane_t<T> &far() const
        { return planes[5]; }


        //==============
        //----GET SHAPE
        //==============
        constexpr  points get_points()const
        {
            points vts;
            vts.v[0] = plane_t<T>::overlap(planes[4],  planes[0],    planes[2]);
            vts.v[1] = plane_t<T>::overlap(planes[4],  planes[0],    planes[3]);
            vts.v[2] = plane_t<T>::overlap(planes[4],  planes[1],    planes[2]);
            vts.v[3] = plane_t<T>::overlap(planes[4],  planes[1],    planes[3]);
            vts.v[4] = plane_t<T>::overlap(planes[5],  planes[0],    planes[2]);
            vts.v[5] = plane_t<T>::overlap(planes[5],  planes[0],    planes[3]);
            vts.v[6] = plane_t<T>::overlap(planes[5],  planes[1],    planes[2]);
            vts.v[7] = plane_t<T>::overlap(planes[5],  planes[1],    planes[3]);
            return vts;
        }//()


        //==============
        //----CREATE  (from a projection * view matrix, OpenGL convention: the normals point inside)
        //==============

        static constexpr frustum_t create(const mat4_t<T> &_m)
        {
            // the rows of the column-major matrix
            vec4_t<T> row0{_m.r0.x, _m.r1.x, _m.r2.x, _m.r3.x};
            vec4_t<T> row1{_m.r0.y, _m.r1.y, _m.r2.y, _m.r3.y};
            vec4_t<T> row2{_m.r0.z, _m.r1.z, _m.r2.z, _m.r3.z};
            vec4_t<T> row3{_m.r0.w, _m.r1.w, _m.r2.w, _m.r3.w};

            // a * x + b * y + c * z + w >= 0 inside the frustum
            vec4_t<T> eq[6] = {
                    row3 - row1,    // top
                    row3 + row1,    // bottom
                    row3 + row0,    // left
                    row3 - row0,    // right
                    row3 + row2,    // near
                    row3 - row2     // far
            };//<

            frustum_t tmp;
            for(uint32_t i = 0; i < 6; ++i){
                T mag = T(1) / length<T>(eq[i].xyz);
                tmp.planes[i].normal   = eq[i].xyz * mag;
                tmp.planes[i].distance = -eq[i].w * mag;
            }//-

            return tmp;
        }//()


    };//[]


}//{}

#endif //EDERA_MATH_FRUSTUM_H
