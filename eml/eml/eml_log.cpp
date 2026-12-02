//
// Created by Fabio Gagliardi on 2/26/2017.
//

#include "eml_log.h"


namespace eml{


    void log(const  vec2_t<float> &_v) {
        printf("vec2<%.4f %.4f>\n", _v.x, _v.y);
    }//()

    void log(const  vec3_t<float> &_v) {
        printf("vec3<%.4f %.4f %.4f>\n", _v.x, _v.y, _v.z);
    }//()

    void log(const  vec4_t<float> &_v) {
        printf("vec4<%.4f %.4f %.4f %.4f>\n", _v.x, _v.y, _v.z, _v.w);
    }//()



    void log(const  vec2_t<int> &_v) {
        printf("vec2<%d %d>\n", _v.x, _v.y);
    }//()

    void log(const  vec3_t<int> &_v) {
        printf("vec3<%d %d %d>\n", _v.x, _v.y, _v.z);
    }//()

    void log(const  vec4_t<int> &_v) {
        printf("vec4<%d %d %d %d>\n", _v.x, _v.y, _v.z, _v.w);
    }//()



    void log(const  quat_t<float> &_q) {
        printf("quat<%.4f %.4f %.4f %.4f>\n", _q.w, _q.x, _q.y, _q.z);
    }//()

    void log(const  dual_quat_t<float> &_q) {
        printf("dual_quat<%.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f>\n",
               _q.r.w, _q.r.x, _q.r.y, _q.r.z,
               _q.d.w, _q.d.x, _q.d.y, _q.d.z);
    }//()

    // the matrices are printed row by row (mat2 and mat4 are stored by columns)
    void log(const mat2_t<float> &_m) {
        printf("mat2[%.4f %.4f\n"
               "     %.4f %.4f]\n",
               _m.r0.x, _m.r1.x,
               _m.r0.y, _m.r1.y);//<
    }//()

    void log(const mat3_t<float> &_m) {
        printf("mat3[%.4f %.4f %.4f\n"
               "     %.4f %.4f %.4f\n"
               "     %.4f %.4f %.4f]\n",
                    _m.e[0], _m.e[1], _m.e[2],
                    _m.e[3], _m.e[4], _m.e[5],
                    _m.e[6], _m.e[7], _m.e[8]);//<
    }//()

    void log(const mat4_t<float> &_m) {
        printf("mat4[%.4f %.4f %.4f %.4f\n"
               "     %.4f %.4f %.4f %.4f\n"
               "     %.4f %.4f %.4f %.4f\n"
               "     %.4f %.4f %.4f %.4f]\n",
               _m.r0.x, _m.r1.x, _m.r2.x, _m.r3.x,
               _m.r0.y, _m.r1.y, _m.r2.y, _m.r3.y,
               _m.r0.z, _m.r1.z, _m.r2.z, _m.r3.z,
               _m.r0.w, _m.r1.w, _m.r2.w, _m.r3.w);//<
    }//()


}//{}