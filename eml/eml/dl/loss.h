//
// Created by Fabio Gagliardi on 12/4/2026.
//
// loss functions: they return a var with one element (the mean over the batch), ready for backward()
//

#ifndef EDERA_MATH_DL_LOSS_H
#define EDERA_MATH_DL_LOSS_H

#include "eml/dl/autograd.h"



namespace eml::dl{



    /// mean of (prediction - target)^2 over all the elements (same shape, or broadcastable)
    template<typename T> var<T> mse_loss(const var<T> &_pred, const var<T> &_target)
    {
        var<T> d = _pred - _target;
        return mean(d * d);
    }//()

    template<typename T> var<T> mse_loss(const var<T> &_pred, const tensor<T> &_target)
    {
        return mse_loss(_pred, var<T>{_target});
    }//()


    /// mean of |prediction - target|
    template<typename T> var<T> l1_loss(const var<T> &_pred, const tensor<T> &_target)
    {
        return mean(abs(_pred - var<T>{_target}));
    }//()


    /// negative log likelihood: _log_probs (N, C) (from log_softmax), _target (N) with the class indices
    template<typename T> var<T> nll_loss(const var<T> &_log_probs, const tensor<int64_t> &_target)
    {
        EML_DL_CHECK(_log_probs.rank() == 2 && _target.rank() == 1 && _target.size(0) == _log_probs.size(0),
                     "nll_loss: log_probs %s and target %s, (N, C) and (N) expected",
                     EML_SHAPE(_log_probs.shape()), EML_SHAPE(_target.shape()));
        var<T> onehot{one_hot<T>(_target, _log_probs.size(1))};
        return -mean(sum(_log_probs * onehot, 1));
    }//()


    /// cross-entropy on the raw scores: _logits (N, C), _target (N) with the class indices.
    /// it is log_softmax + nll_loss, stable for large logits
    template<typename T> var<T> cross_entropy(const var<T> &_logits, const tensor<int64_t> &_target)
    {
        return nll_loss(log_softmax(_logits, 1), _target);
    }//()


    /// binary cross-entropy on the raw scores: _target with values in [0, 1], same shape as _logits.
    /// stable form: max(x, 0) - x * y + log(1 + exp(-|x|)); the gradient is (sigmoid(x) - y) / N
    template<typename T> var<T> binary_cross_entropy_with_logits(const var<T> &_logits, const tensor<T> &_target)
    {
        EML_DL_CHECK(_logits.shape() == _target.shape(), "binary_cross_entropy_with_logits: logits %s and target %s",
                     EML_SHAPE(_logits.shape()), EML_SHAPE(_target.shape()));
        tensor<T> x = _logits.value();
        tensor<T> y = _target;
        const T n = T(x.numel());
        tensor<T> l = mean(zip(x, y, [](T xv, T yv){
            T ax = xv < T(0) ? -xv : xv;
            return (xv > T(0) ? xv : T(0)) - xv * yv + sycl::log1p(sycl::exp(-ax));
        }));
        return detail::make_op(l, {&_logits}, "bce_with_logits",
            [=](const tensor<T> &g, const bool*){
                tensor<T> d = zip(sigmoid(x), y, [=](T s, T yv){ return (s - yv) / n; });
                return detail::grads<T>(d * g);
            });
    }//()



}//eml::dl

#endif //EDERA_MATH_DL_LOSS_H
