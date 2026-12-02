//
// Created by Fabio Gagliardi on 3/16/2017.
//

#ifndef EDERA_MATH_POINTS_H
#define EDERA_MATH_POINTS_H

#include "r4_types.h"

namespace eml{

    template <typename T, uint32_t N>
    struct points_t
    {
        vec3_t<T> v[N];

        constexpr points_t(){
            for(uint32_t i = 0; i < N; ++i)
                v[i] = {0, 0, 0};
        }//()


        constexpr points_t(const points_t &_v){
            for(uint32_t i = 0; i < N; ++i)
                v[i] = _v.v[i];
        }//()


        constexpr points_t& operator =(const points_t &_v){
            for(uint32_t i = 0; i < N; ++i)
                v[i] = _v.v[i];
            return  *this;
        }//()



        //----[access operator]
        constexpr const vec3_t<T>& operator[](uint32_t i)const{
            return v[i];
        }//()

        constexpr vec3_t<T>& operator[](uint32_t i){
            return v[i];
        }//()



        // note: vec3_t is padded to 4 components, the points are not tightly packed
        constexpr const T* data()const{
            return reinterpret_cast<const T *>(&v[0]);
        }//()
    };//[]


}//{}

#endif //EDERA_MATH_POINTS_H
