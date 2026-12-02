//
// Created by Fabio Gagliardi on 3/16/2017.
//

#ifndef EDERA_MATH_LINE_H
#define EDERA_MATH_LINE_H

#include "vec.h"

namespace eml{

    //----[line 2d]  (segment from p0 to p1)
    template <typename T>
    struct line2d_t
    {
        vec2_t<T> p0{};
        vec2_t<T> p1{};


        constexpr line2d_t()= default;

        constexpr line2d_t(const vec2_t<T> &_p0, const vec2_t<T> &_p1)
                :p0{_p0}
                ,p1{_p1}
        {}//()


        constexpr line2d_t(const line2d_t &_l)
                :p0{_l.p0}
                ,p1{_l.p1}
        {}//()


        constexpr line2d_t& operator =(const line2d_t &_l)
        {
            p0 = _l.p0;
            p1 = _l.p1;
            return *this;
        }//()
    };//[]




    //----[line 3d]  (segment from p0 to p1)
    template <typename T>
    struct line_t
    {
        vec3_t<T> p0;
        vec3_t<T> p1;

        constexpr line_t()
                :p0{0, 0, 0}
                ,p1{0, 0, 0}
        {}//()

        constexpr line_t(vec3_t<T> _p0, vec3_t<T> _p1)
                :p0{_p0}
                ,p1{_p1}
        {}//()


        constexpr line_t(const line_t &_l)
                :p0{_l.p0}
                ,p1{_l.p1}
        {}//()


        constexpr line_t& operator =(const line_t &_l){
            p0 = _l.p0;
            p1 = _l.p1;
            return *this;
        }//()
    };//[]



//======================================================================================================================
//----COMMONS
//======================================================================================================================

    //----[line 2d]
    template<typename T> constexpr bool operator ==(const line2d_t<T> &_a, const line2d_t<T> &_b){return  isequal(_a.p0, _b.p0) && isequal(_a.p1, _b.p1);}
    template<typename T> constexpr bool operator !=(const line2d_t<T> &_a, const line2d_t<T> &_b){return !(_a == _b);}

    //----[line 3d]
    template<typename T> constexpr bool operator ==(const line_t<T> &_a, const line_t<T> &_b){return  isequal(_a.p0, _b.p0) && isequal(_a.p1, _b.p1);}
    template<typename T> constexpr bool operator !=(const line_t<T> &_a, const line_t<T> &_b){return  !(_a == _b);}




//======================================================================================================================
//----LENGTH
//======================================================================================================================

    template<typename T> constexpr T length(const line2d_t<T> &_a)    {return distance(_a.p0, _a.p1);}
    template<typename T> constexpr T length_sq(const line2d_t<T> &_a) {return distance_sq(_a.p0, _a.p1);}

    template<typename T> constexpr T length(const line_t<T> &_a)      {return distance(_a.p0, _a.p1);}
    template<typename T> constexpr T length_sq(const line_t<T> &_a)   {return distance_sq(_a.p0, _a.p1);}


}//{}

#endif //EDERA_MATH_LINE_H
