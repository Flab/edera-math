//
// deep learning part of eml: tensors on SYCL devices (AdaptiveCpp)
// separate from eml.h: it needs a SYCL compiler (acpp) and libstdc++
//

#ifndef EDERA_MATH_DL_H
#define EDERA_MATH_DL_H

#include "eml/geom/rn/dl_allocator.h"
#include "eml/geom/rn/dl_context.h"
#include "eml/geom/rn/tensor.h"
#include "eml/geom/rn/tensor_ops.h"

namespace eml::dl{
    using tensorf = tensor<float>;
    using tensord = tensor<double>;
}//eml::dl

#endif //EDERA_MATH_DL_H
