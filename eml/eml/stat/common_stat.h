//
// Created by Fabio Gagliardi on 2/27/2017.
//

#ifndef EDERA_MATH_COMMON_STAT_H
#define EDERA_MATH_COMMON_STAT_H

#include "eml/common_math.h"
#include "eml/geom/rn/n_vec.h"

namespace eml{




//======================================================================================================================
//----AVERRAGE
//======================================================================================================================

    template<typename T> constexpr T average(const T *_ns, size_t count)
    {
        T u = T(0);

        for (size_t i = 0; i < count; ++i) {
            u += _ns[i];
        }//-

        return u / T(count);
    }//()






//======================================================================================================================
//----VARIANCE
//======================================================================================================================

    template<typename T> constexpr T variance(const T *_ns, size_t count)
    {
        T u = average(_ns, count);

        T sig2 = T(0);
        for (size_t i = 0; i < count; ++i) {
            T tmp = (_ns[i] - u);
            sig2 += tmp * tmp;
        }//-

        return sig2 / T(count);
    }//()


}//{}

#endif //EDERA_MATH_COMMON_STAT_H
