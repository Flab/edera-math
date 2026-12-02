//
// Created by Fabio Gagliardi on 2/26/2017.
//

#ifndef EDERA_MATH_EML_LOG_H
#define EDERA_MATH_EML_LOG_H

#include "eml/geom/r4/r4_types.h"
#include "eml/geom/rn/rn_types.h"

namespace eml{

    //=========
    //---R4
    //=========
    void log(const vec2_t<float> &_v);
    void log(const vec3_t<float> &_v);
    void log(const vec4_t<float> &_v);

    void log(const vec2_t<int> &_v);
    void log(const vec3_t<int> &_v);
    void log(const vec4_t<int> &_v);

    void log(const quat_t<float> &_q);
    void log(const dual_quat_t<float> &_q);

    void log(const mat2_t<float> &_m);
    void log(const mat3_t<float> &_m);
    void log(const mat4_t<float> &_m);



    //=========
    //---RN
    //=========
    template<size_t N> void log(const vecn_t<float, N> &_v)
    {
        printf("vec_%zu<\n\t", N);
        for(size_t i = 0; i < N; ++i){
            printf("%.4f ", _v[i]);
            if((i + 1) % 10 == 0 && (i + 1) < N)
                printf("\n\t");
        }//---
        printf("\n>\n");
    }//()

    // printed row by row
    template<size_t C, size_t R> void log(const matn_t<float, C, R> &_mat)
    {
        printf("mat_%zu_%zu[\n", C, R);
        for(size_t r = 0; r < R; ++r){
            printf("\t");
            for(size_t c = 0; c < C; ++c){
                printf("%.4f ", _mat[c][r]);
            }//--
            printf("\n");
        }//-
        printf("]\n");
    }//()



}//{}


#endif //EDERA_MATH_EML_LOG_H
