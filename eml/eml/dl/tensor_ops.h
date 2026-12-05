//
// operations on the tensors: element by element (with broadcasting), reductions, matmul, softmax
// all the operations are asynchronous on the queue of the tensors
//

#ifndef EDERA_MATH_TENSOR_OPS_H
#define EDERA_MATH_TENSOR_OPS_H

#include "eml/geom/rn/tensor.h"

#include <cmath>
#include <limits>



namespace eml::dl{



//======================================================================================================================
//----BROADCASTING  (numpy rules: aligned to the right, a dimension 1 is repeated)
//======================================================================================================================

    inline shape_t broadcast_shape(const shape_t &_a, const shape_t &_b)
    {
        size_t r = std::max(_a.size(), _b.size());
        shape_t out(r);
        for (size_t i = 0; i < r; ++i) {
            int64_t da = i < r - _a.size() ? 1 : _a[i - (r - _a.size())];
            int64_t db = i < r - _b.size() ? 1 : _b[i - (r - _b.size())];
            if (da != db && da != 1 && db != 1)
                throw std::invalid_argument{"eml::dl: shapes " + to_string(_a) + " and " + to_string(_b) +
                                            " cannot be broadcast"};
            out[i] = da == 1 ? db : da;
        }
        return out;
    }//()


    namespace detail{

        template<typename T> void same_context(const tensor<T> &_a, const tensor<T> &_b)
        {
            if (_a.ctx() != _b.ctx())
                throw std::invalid_argument{"eml::dl: tensors on different contexts, use to()"};
        }//()

    }//detail




//======================================================================================================================
//----MAP AND ZIP  (any function that can run on the device)
//======================================================================================================================

    /// out[i] = f(a[i])
    template<typename T, typename F> tensor<T> map(const tensor<T> &_a, F _f)
    {
        tensor<T> out = tensor<T>::empty(_a.shape(), _a.ctx());
        if (out.numel() == 0)
            return out;

        T *o = out.data();
        const T *a = _a.base();
        if (_a.is_contiguous()) {
            const T *ad = _a.data();
            _a.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> i){ o[i] = _f(ad[i]); });
        } else {
            layout la = _a.get_layout();
            _a.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> i){
                o[i] = _f(a[la.offset_of(int64_t(i[0]))]);
            });
        }
        return out;
    }//()


    /// out[i] = f(a[i], b[i]) with broadcasting
    template<typename T, typename F> tensor<T> zip(const tensor<T> &_a, const tensor<T> &_b, F _f)
    {
        detail::same_context(_a, _b);
        shape_t shape = broadcast_shape(_a.shape(), _b.shape());
        tensor<T> out = tensor<T>::empty(shape, _a.ctx());
        if (out.numel() == 0)
            return out;

        T *o = out.data();
        if (_a.is_contiguous() && _b.is_contiguous() && _a.shape() == _b.shape()) {
            const T *a = _a.data();
            const T *b = _b.data();
            _a.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> i){ o[i] = _f(a[i], b[i]); });
        } else {
            tensor<T> ea = _a.expand(shape);
            tensor<T> eb = _b.expand(shape);
            const T *a = ea.base();
            const T *b = eb.base();
            layout la = ea.get_layout(), lb = eb.get_layout();
            _a.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> i){
                int64_t k = int64_t(i[0]);
                o[i] = _f(a[la.offset_of(k)], b[lb.offset_of(k)]);
            });
        }
        return out;
    }//()


    /// a = f(a, b) in place, b is broadcast to the shape of a
    template<typename T, typename F> tensor<T>& zip_(tensor<T> &_a, const tensor<T> &_b, F _f)
    {
        detail::same_context(_a, _b);
        if (_a.numel() == 0)
            return _a;

        tensor<T> eb = _b.expand(_a.shape());
        T *a = _a.base();
        const T *b = eb.base();
        layout la = _a.get_layout(), lb = eb.get_layout();
        _a.queue().parallel_for(sycl::range<1>(size_t(_a.numel())), [=](sycl::id<1> i){
            int64_t k = int64_t(i[0]);
            T &x = a[la.offset_of(k)];
            x = _f(x, b[lb.offset_of(k)]);
        });
        return _a;
    }//()




//======================================================================================================================
//----ELEMENT BY ELEMENT
//======================================================================================================================

    template<typename T> tensor<T> operator +(const tensor<T> &_a, const tensor<T> &_b) { return zip(_a, _b, [](T x, T y){ return x + y; }); }
    template<typename T> tensor<T> operator -(const tensor<T> &_a, const tensor<T> &_b) { return zip(_a, _b, [](T x, T y){ return x - y; }); }
    template<typename T> tensor<T> operator *(const tensor<T> &_a, const tensor<T> &_b) { return zip(_a, _b, [](T x, T y){ return x * y; }); }
    template<typename T> tensor<T> operator /(const tensor<T> &_a, const tensor<T> &_b) { return zip(_a, _b, [](T x, T y){ return x / y; }); }

    template<typename T> tensor<T> operator +(const tensor<T> &_a, T _s) { return map(_a, [=](T x){ return x + _s; }); }
    template<typename T> tensor<T> operator -(const tensor<T> &_a, T _s) { return map(_a, [=](T x){ return x - _s; }); }
    template<typename T> tensor<T> operator *(const tensor<T> &_a, T _s) { return map(_a, [=](T x){ return x * _s; }); }
    template<typename T> tensor<T> operator /(const tensor<T> &_a, T _s) { return map(_a, [=](T x){ return x / _s; }); }

    template<typename T> tensor<T> operator +(T _s, const tensor<T> &_a) { return map(_a, [=](T x){ return _s + x; }); }
    template<typename T> tensor<T> operator -(T _s, const tensor<T> &_a) { return map(_a, [=](T x){ return _s - x; }); }
    template<typename T> tensor<T> operator *(T _s, const tensor<T> &_a) { return map(_a, [=](T x){ return _s * x; }); }
    template<typename T> tensor<T> operator /(T _s, const tensor<T> &_a) { return map(_a, [=](T x){ return _s / x; }); }

    template<typename T> tensor<T> operator -(const tensor<T> &_a) { return map(_a, [](T x){ return -x; }); }

    template<typename T> tensor<T>& operator +=(tensor<T> &_a, const tensor<T> &_b) { return zip_(_a, _b, [](T x, T y){ return x + y; }); }
    template<typename T> tensor<T>& operator -=(tensor<T> &_a, const tensor<T> &_b) { return zip_(_a, _b, [](T x, T y){ return x - y; }); }
    template<typename T> tensor<T>& operator *=(tensor<T> &_a, const tensor<T> &_b) { return zip_(_a, _b, [](T x, T y){ return x * y; }); }
    template<typename T> tensor<T>& operator /=(tensor<T> &_a, const tensor<T> &_b) { return zip_(_a, _b, [](T x, T y){ return x / y; }); }

    /// a += alpha * b (for the optimizers)
    template<typename T> tensor<T>& axpy_(tensor<T> &_a, T _alpha, const tensor<T> &_b)
    {
        return zip_(_a, _b, [=](T x, T y){ return x + _alpha * y; });
    }//()


    template<typename T> tensor<T> maximum(const tensor<T> &_a, const tensor<T> &_b) { return zip(_a, _b, [](T x, T y){ return x > y ? x : y; }); }
    template<typename T> tensor<T> minimum(const tensor<T> &_a, const tensor<T> &_b) { return zip(_a, _b, [](T x, T y){ return x < y ? x : y; }); }

    template<typename T> tensor<T> abs (const tensor<T> &_a) { return map(_a, [](T x){ return x < T(0) ? -x : x; }); }
    template<typename T> tensor<T> exp (const tensor<T> &_a) { return map(_a, [](T x){ return sycl::exp(x); }); }
    template<typename T> tensor<T> log (const tensor<T> &_a) { return map(_a, [](T x){ return sycl::log(x); }); }
    template<typename T> tensor<T> sqrt(const tensor<T> &_a) { return map(_a, [](T x){ return sycl::sqrt(x); }); }
    template<typename T> tensor<T> tanh(const tensor<T> &_a) { return map(_a, [](T x){ return sycl::tanh(x); }); }
    template<typename T> tensor<T> pow (const tensor<T> &_a, T _e) { return map(_a, [=](T x){ return sycl::pow(x, _e); }); }

    template<typename T> tensor<T> relu(const tensor<T> &_a) { return map(_a, [](T x){ return x > T(0) ? x : T(0); }); }

    template<typename T> tensor<T> sigmoid(const tensor<T> &_a)
    {
        // stable form: exp of a negative number only
        return map(_a, [](T x){
            if (x >= T(0))
                return T(1) / (T(1) + sycl::exp(-x));
            T e = sycl::exp(x);
            return e / (T(1) + e);
        });
    }//()




//======================================================================================================================
//----REDUCTIONS
//======================================================================================================================

    namespace detail{

        /// whole tensor -> rank 0 tensor: 2 passes, the first one with coalesced reads
        template<typename T, typename Op> tensor<T> reduce_all(const tensor<T> &_a, T _init, Op _op)
        {
            tensor<T> c = _a.contiguous();
            const int64_t n = c.numel();
            tensor<T> out = tensor<T>::empty({}, c.ctx());
            T *o = out.data();

            const int64_t parts = std::max<int64_t>(1, std::min<int64_t>(n, 4096));
            tensor<T> partial = tensor<T>::empty({parts}, c.ctx());
            T *p = partial.data();
            const T *x = c.data();

            c.queue().parallel_for(sycl::range<1>(size_t(parts)), [=](sycl::id<1> i){
                T acc = _init;
                for (int64_t j = int64_t(i[0]); j < n; j += parts)
                    acc = _op(acc, x[j]);
                p[i] = acc;
            });
            c.queue().single_task([=](){
                T acc = _init;
                for (int64_t j = 0; j < parts; ++j)
                    acc = _op(acc, p[j]);
                o[0] = acc;
            });
            return out;
        }//()


        /// the contiguous tensor seen as (outer, size of dim, inner)
        struct dim_split
        {
            int64_t outer = 1, size = 1, inner = 1;

            dim_split(const shape_t &_shape, int _dim)
            {
                for (int i = 0; i < int(_shape.size()); ++i) {
                    if (i < _dim)       outer *= _shape[size_t(i)];
                    else if (i > _dim)  inner *= _shape[size_t(i)];
                    else                size   = _shape[size_t(i)];
                }
            }//()
        };//----


        inline shape_t reduced_shape(shape_t _shape, int _dim, bool _keepdim)
        {
            if (_keepdim)
                _shape[size_t(_dim)] = 1;
            else
                _shape.erase(_shape.begin() + _dim);
            return _shape;
        }//()


        /// reduction along one dimension: one work-item for each output element
        template<typename T, typename Op, typename Fin>
        tensor<T> reduce_dim(const tensor<T> &_a, int _dim, bool _keepdim, T _init, Op _op, Fin _fin)
        {
            int dim = normalize_dim(_dim, _a.rank());
            tensor<T> c = _a.contiguous();
            dim_split s{c.shape(), dim};

            tensor<T> out = tensor<T>::empty(reduced_shape(c.shape(), dim, _keepdim), c.ctx());
            if (out.numel() == 0)
                return out;

            const T *x = c.data();
            T *o = out.data();
            c.queue().parallel_for(sycl::range<1>(size_t(s.outer * s.inner)), [=](sycl::id<1> i){
                int64_t ou = int64_t(i[0]) / s.inner;
                int64_t in = int64_t(i[0]) % s.inner;
                const T *row = x + ou * s.size * s.inner + in;
                T acc = _init;
                for (int64_t k = 0; k < s.size; ++k)
                    acc = _op(acc, row[k * s.inner]);
                o[i] = _fin(acc, s.size);
            });
            return out;
        }//()

    }//detail


    template<typename T> tensor<T> sum(const tensor<T> &_a)
    {
        return detail::reduce_all(_a, T(0), [](T x, T y){ return x + y; });
    }//()

    template<typename T> tensor<T> mean(const tensor<T> &_a)
    {
        return sum(_a) / T(_a.numel());
    }//()

    template<typename T> tensor<T> max(const tensor<T> &_a)
    {
        if (_a.numel() == 0)
            throw std::invalid_argument{"eml::dl::max: empty tensor"};
        return detail::reduce_all(_a, std::numeric_limits<T>::lowest(), [](T x, T y){ return x > y ? x : y; });
    }//()

    template<typename T> tensor<T> min(const tensor<T> &_a)
    {
        if (_a.numel() == 0)
            throw std::invalid_argument{"eml::dl::min: empty tensor"};
        return detail::reduce_all(_a, std::numeric_limits<T>::max(), [](T x, T y){ return x < y ? x : y; });
    }//()


    template<typename T> tensor<T> sum(const tensor<T> &_a, int _dim, bool _keepdim = false)
    {
        return detail::reduce_dim(_a, _dim, _keepdim, T(0),
                                  [](T x, T y){ return x + y; }, [](T acc, int64_t){ return acc; });
    }//()

    template<typename T> tensor<T> mean(const tensor<T> &_a, int _dim, bool _keepdim = false)
    {
        return detail::reduce_dim(_a, _dim, _keepdim, T(0),
                                  [](T x, T y){ return x + y; }, [](T acc, int64_t n){ return acc / T(n); });
    }//()

    template<typename T> tensor<T> max(const tensor<T> &_a, int _dim, bool _keepdim = false)
    {
        return detail::reduce_dim(_a, _dim, _keepdim, std::numeric_limits<T>::lowest(),
                                  [](T x, T y){ return x > y ? x : y; }, [](T acc, int64_t){ return acc; });
    }//()


    /// index of the max along a dimension (the first one if repeated)
    template<typename T> tensor<int64_t> argmax(const tensor<T> &_a, int _dim, bool _keepdim = false)
    {
        int dim = normalize_dim(_dim, _a.rank());
        tensor<T> c = _a.contiguous();
        detail::dim_split s{c.shape(), dim};

        tensor<int64_t> out = tensor<int64_t>::empty(detail::reduced_shape(c.shape(), dim, _keepdim), c.ctx());
        if (out.numel() == 0)
            return out;

        const T *x = c.data();
        int64_t *o = out.data();
        c.queue().parallel_for(sycl::range<1>(size_t(s.outer * s.inner)), [=](sycl::id<1> i){
            int64_t ou = int64_t(i[0]) / s.inner;
            int64_t in = int64_t(i[0]) % s.inner;
            const T *row = x + ou * s.size * s.inner + in;
            int64_t best = 0;
            for (int64_t k = 1; k < s.size; ++k)
                if (row[k * s.inner] > row[best * s.inner])
                    best = k;
            o[i] = best;
        });
        return out;
    }//()




//======================================================================================================================
//----SOFTMAX
//======================================================================================================================

    namespace detail{

        template<typename T> tensor<T> softmax_impl(const tensor<T> &_a, int _dim, bool _log)
        {
            int dim = normalize_dim(_dim, _a.rank());
            tensor<T> c = _a.contiguous();
            dim_split s{c.shape(), dim};

            tensor<T> out = tensor<T>::empty(c.shape(), c.ctx());
            if (out.numel() == 0)
                return out;

            const T *x = c.data();
            T *o = out.data();
            c.queue().parallel_for(sycl::range<1>(size_t(s.outer * s.inner)), [=](sycl::id<1> i){
                int64_t ou = int64_t(i[0]) / s.inner;
                int64_t in = int64_t(i[0]) % s.inner;
                int64_t base = ou * s.size * s.inner + in;

                // the max is subtracted: exp does not overflow
                T m = x[base];
                for (int64_t k = 1; k < s.size; ++k)
                    m = sycl::fmax(m, x[base + k * s.inner]);
                T sum = T(0);
                for (int64_t k = 0; k < s.size; ++k)
                    sum += sycl::exp(x[base + k * s.inner] - m);

                if (_log) {
                    T lse = m + sycl::log(sum);
                    for (int64_t k = 0; k < s.size; ++k)
                        o[base + k * s.inner] = x[base + k * s.inner] - lse;
                } else {
                    for (int64_t k = 0; k < s.size; ++k)
                        o[base + k * s.inner] = sycl::exp(x[base + k * s.inner] - m) / sum;
                }
            });
            return out;
        }//()

    }//detail

    template<typename T> tensor<T> softmax    (const tensor<T> &_a, int _dim = -1) { return detail::softmax_impl(_a, _dim, false); }
    template<typename T> tensor<T> log_softmax(const tensor<T> &_a, int _dim = -1) { return detail::softmax_impl(_a, _dim, true); }




//======================================================================================================================
//----MATMUL
//======================================================================================================================

    /// (M,K)@(K,N) -> (M,N)  |  (B,M,K)@(B,K,N) -> (B,M,N)  |  (B,M,K)@(K,N) -> (B,M,N)
    /// tiles of 16x16 in local memory
    template<typename T> tensor<T> matmul(const tensor<T> &_a, const tensor<T> &_b)
    {
        detail::same_context(_a, _b);
        if (_a.rank() < 2 || _a.rank() > 3 || _b.rank() < 2 || _b.rank() > 3 || (_a.rank() == 2 && _b.rank() == 3))
            throw std::invalid_argument{"eml::dl::matmul: shapes " + to_string(_a.shape()) + " and " + to_string(_b.shape())};

        const int64_t batch = _a.rank() == 3 ? _a.size(0) : 1;
        const int64_t M = _a.size(-2), K = _a.size(-1);
        const int64_t N = _b.size(-1);
        if (_b.size(-2) != K || (_b.rank() == 3 && _b.size(0) != batch))
            throw std::invalid_argument{"eml::dl::matmul: shapes " + to_string(_a.shape()) + " and " + to_string(_b.shape())};

        shape_t out_shape = _a.rank() == 3 ? shape_t{batch, M, N} : shape_t{M, N};
        tensor<T> out = tensor<T>::empty(out_shape, _a.ctx());
        if (out.numel() == 0)
            return out;
        if (K == 0) {
            out.fill(T(0));
            return out;
        }

        tensor<T> ca = _a.contiguous();
        tensor<T> cb = _b.contiguous();
        const T *a = ca.data();
        const T *b = cb.data();
        T *o = out.data();
        const int64_t a_step = M * K;
        const int64_t b_step = _b.rank() == 3 ? K * N : 0;     // 0: the same B for every batch

        constexpr size_t ts = 16;
        auto up = [](int64_t v){ return size_t((v + int64_t(ts) - 1) / int64_t(ts)) * ts; };
        sycl::nd_range<3> nd{sycl::range<3>(size_t(batch), up(M), up(N)), sycl::range<3>(1, ts, ts)};

        _a.queue().submit([&](sycl::handler &h){
            sycl::local_accessor<T, 2> as{sycl::range<2>(ts, ts), h};
            sycl::local_accessor<T, 2> bs{sycl::range<2>(ts, ts), h};

            h.parallel_for(nd, [=](sycl::nd_item<3> it){
                const int64_t bi  = int64_t(it.get_global_id(0));
                const int64_t row = int64_t(it.get_global_id(1));
                const int64_t col = int64_t(it.get_global_id(2));
                const size_t  lr  = it.get_local_id(1);
                const size_t  lc  = it.get_local_id(2);

                const T *ab = a + bi * a_step;
                const T *bb = b + bi * b_step;
                T acc = T(0);

                for (int64_t t = 0; t < K; t += int64_t(ts)) {
                    as[lr][lc] = (row < M && t + int64_t(lc) < K) ? ab[row * K + t + int64_t(lc)] : T(0);
                    bs[lr][lc] = (t + int64_t(lr) < K && col < N) ? bb[(t + int64_t(lr)) * N + col] : T(0);
                    sycl::group_barrier(it.get_group());

                    for (size_t k = 0; k < ts; ++k)
                        acc += as[lr][k] * bs[k][lc];
                    sycl::group_barrier(it.get_group());
                }

                if (row < M && col < N)
                    o[bi * M * N + row * N + col] = acc;
            });
        });
        return out;
    }//()




//======================================================================================================================
//----COMPARE  (on the host: for the tests and the checks)
//======================================================================================================================

    /// |a - b| <= atol + rtol * |b| for every element (same shape)
    template<typename T> bool allclose(const tensor<T> &_a, const tensor<T> &_b, T _rtol = T(1e-5), T _atol = T(1e-6))
    {
        if (_a.shape() != _b.shape())
            return false;
        std::vector<T> a = _a.to_host();
        std::vector<T> b = _b.to_host();
        for (size_t i = 0; i < a.size(); ++i) {
            T d = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
            T m = b[i] < T(0) ? -b[i] : b[i];
            if (!(d <= _atol + _rtol * m))
                return false;
        }
        return true;
    }//()



}//eml::dl

#endif //EDERA_MATH_TENSOR_OPS_H
