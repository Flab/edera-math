//
// Created by Fabio Gagliardi on 12/2/2026.
//
// deep learning part of eml: tensors, autograd and neural networks on SYCL devices (AdaptiveCpp)
// separate from eml.h: it needs a SYCL compiler (acpp), libstdc++ and the edera containers
//

#ifndef EDERA_MATH_DL_H
#define EDERA_MATH_DL_H

#include "eml/dl/core.h"
#include "eml/dl/allocator.h"
#include "eml/dl/context.h"
#include "eml/dl/tensor.h"
#include "eml/dl/tensor_ops.h"
#include "eml/dl/conv_ops.h"
#include "eml/dl/autograd.h"
#include "eml/dl/nn.h"
#include "eml/dl/loss.h"
#include "eml/dl/optim.h"
#include "eml/dl/serialize.h"
#include "eml/dl/data.h"

namespace eml::dl{
    using tensorf = tensor<float>;
    using tensord = tensor<double>;
    using varf    = var<float>;
    using vard    = var<double>;
}//eml::dl

#endif //EDERA_MATH_DL_H
