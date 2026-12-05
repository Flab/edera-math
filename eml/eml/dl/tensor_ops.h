//
// Created by Fabio Gagliardi on 12/2/2026.
//
// operations on the tensors: element by element (with broadcasting), reductions, matmul, softmax
// all the operations are asynchronous on the queue of the tensors
//

#ifndef EDERA_MATH_DL_TENSOR_OPS_H
#define EDERA_MATH_DL_TENSOR_OPS_H

#include "eml/dl/tensor.h"

#include <limits>



namespace eml::dl{



//======================================================================================================================
//----BROADCASTING  (numpy rules: aligned to the right, a dimension 1 is repeated)
//======================================================================================================================

    inline shape_t broadcast_shape(const shape_t &_a, const shape_t &_b)
    {
        size_t r = max_of(_a.size(), _b.size());
        shape_t out;
        for (size_t i = 0; i < r; ++i) {
            int64_t da = i < r - _a.size() ? 1 : _a[i - (r - _a.size())];
            int64_t db = i < r - _b.size() ? 1 : _b[i - (r - _b.size())];
            EML_DL_CHECK(da == db || da == 1 || db == 1, "shapes %s and %s cannot be broadcast",
                         EML_SHAPE(_a), EML_SHAPE(_b));
            out.push_back(da == 1 ? db : da);
        }//-
        return out;
    }//()


    namespace detail{

        template<typename T> void same_context(const tensor<T> &_a, const tensor<T> &_b)
        {
            EML_DL_CHECK(_a.ctx() == _b.ctx(), "tensors on different contexts, use to()");
        }//()

    }//{}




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
            const layout *ls[1] = {&_a.get_layout()};
            detail::for_each_strided(_a.queue(), detail::make_plan(ls), [=](int64_t i, const detail::offsets<1> &off){
                o[i] = _f(a[off.v[0]]);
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
            const layout *ls[2] = {&ea.get_layout(), &eb.get_layout()};
            detail::for_each_strided(_a.queue(), detail::make_plan(ls), [=](int64_t i, const detail::offsets<2> &off){
                o[i] = _f(a[off.v[0]], b[off.v[1]]);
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

        if (_a.is_contiguous() && _b.is_contiguous() && _a.shape() == _b.shape()) {
            T *a = _a.data();
            const T *b = _b.data();
            _a.queue().parallel_for(sycl::range<1>(size_t(_a.numel())), [=](sycl::id<1> i){ a[i] = _f(a[i], b[i]); });
            return _a;
        }

        tensor<T> eb = _b.expand(_a.shape());
        T *a = _a.base();
        const T *b = eb.base();
        const layout *ls[2] = {&_a.get_layout(), &eb.get_layout()};
        detail::for_each_strided(_a.queue(), detail::make_plan(ls), [=](int64_t, const detail::offsets<2> &off){
            T &x = a[off.v[0]];
            x = _f(x, b[off.v[1]]);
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

            const int64_t parts = max_of<int64_t>(1, min_of<int64_t>(n, 4096));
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
                }//-
            }//()
        };//[]


        inline shape_t reduced_shape(shape_t _shape, int _dim, bool _keepdim)
        {
            if (_keepdim)
                _shape[size_t(_dim)] = 1;
            else
                _shape.erase(size_t(_dim));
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

    }//{}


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
        EML_DL_CHECK(_a.numel() > 0, "max: empty tensor");
        return detail::reduce_all(_a, std::numeric_limits<T>::lowest(), [](T x, T y){ return x > y ? x : y; });
    }//()

    template<typename T> tensor<T> min(const tensor<T> &_a)
    {
        EML_DL_CHECK(_a.numel() > 0, "min: empty tensor");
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

    }//{}

    template<typename T> tensor<T> softmax    (const tensor<T> &_a, int _dim = -1) { return detail::softmax_impl(_a, _dim, false); }
    template<typename T> tensor<T> log_softmax(const tensor<T> &_a, int _dim = -1) { return detail::softmax_impl(_a, _dim, true); }




//======================================================================================================================
//----MATMUL
//======================================================================================================================

    /// a matrix (the last two dimensions) stored by columns: a transposed view of a contiguous tensor
    template<typename T> bool is_transposed(const tensor<T> &_t)
    {
        return _t.rank() >= 2 && _t.size(-1) > 1 && _t.stride(-1) != 1 && _t.stride(-2) == 1;
    }//()


    namespace detail {

        /// the matmul kernel. a group of TS x TS threads computes a tile of BM x BN = (TS*RT) x (TS*RT) outputs:
        /// every thread keeps RT x RT results in registers. the loop over K goes in steps of BK: the group
        /// copies a BM x BK piece of A and a BK x BN piece of B in local memory, then every thread reads
        /// RT values of A and RT values of B and does RT*RT multiply-adds with them (16 instead of 1 for every
        /// 2 reads: the work is limited by the arithmetic, not by the memory any more).
        ///
        /// the outputs of a thread are not next to each other but TS apart (rows ty, ty+TS, ...; columns
        /// tx, tx+TS, ...): so the threads of a warp write memory next to each other and read local memory
        /// without conflicts. the pieces are loaded with the threads in the direction of the memory: a
        /// matrix stored by rows is read along the rows, a transposed one along the columns
        template<typename T, int TS> void matmul_tiled(sycl::queue &_q, const T *a, const T *b, T *o,
                                                       int64_t batch, int64_t M, int64_t K, int64_t N,
                                                       int64_t a_bs, int64_t a_rs, int64_t a_cs, bool a_by_col,
                                                       int64_t b_bs, int64_t b_rs, int64_t b_cs, bool b_by_col)
        {
            constexpr int RT = 4;                 // outputs per thread in each direction
            constexpr int BM = TS * RT;           // rows of the tile
            constexpr int BN = TS * RT;           // columns of the tile
            constexpr int BK = 16;                // step along K
            constexpr int NT = TS * TS;           // threads of the group
            constexpr int LA = BM * BK / NT;      // elements of A (and of B) loaded by each thread
            static_assert(BM == BN && LA * NT == BM * BK, "matmul: tile sizes");

            auto groups = [](int64_t v, int64_t t){ return size_t((v + t - 1) / t); };
            sycl::nd_range<3> nd{sycl::range<3>(size_t(batch), groups(M, BM) * TS, groups(N, BN) * TS),
                                 sycl::range<3>(1, TS, TS)};

            _q.submit([&](sycl::handler &h){
                // +1: a column of the piece is written by threads next to each other without bank conflicts
                sycl::local_accessor<T, 2> as{sycl::range<2>(BK, BM + 1), h};     // A transposed: as[k][m]
                sycl::local_accessor<T, 2> bs{sycl::range<2>(BK, BN + 1), h};     // bs[k][n]

                h.parallel_for(nd, [=](sycl::nd_item<3> it){
                    const int64_t bi   = int64_t(it.get_global_id(0));
                    const int64_t row0 = int64_t(it.get_group(1)) * BM;
                    const int64_t col0 = int64_t(it.get_group(2)) * BN;
                    const int ty  = int(it.get_local_id(1));
                    const int tx  = int(it.get_local_id(2));
                    const int tid = ty * TS + tx;                                  // next threads: next tid

                    // the LA elements of each tile that this thread loads, computed once: in the loop the
                    // offsets only move by a tile along K. by rows next threads go along the rows of the
                    // matrix, by columns along the columns: next threads read next memory
                    int     am[LA], ak[LA], bk[LA], bn[LA];
                    bool    a_in[LA], b_in[LA];
                    int64_t a_off[LA], b_off[LA];
                    for (int l = 0; l < LA; ++l) {
                        const int e = tid + l * NT;
                        am[l] = a_by_col ? e % BM : e / BK;
                        ak[l] = a_by_col ? e / BM : e % BK;
                        bk[l] = b_by_col ? e % BK : e / BN;
                        bn[l] = b_by_col ? e / BK : e % BN;
                        a_in[l]  = row0 + am[l] < M;
                        b_in[l]  = col0 + bn[l] < N;
                        a_off[l] = bi * a_bs + (row0 + am[l]) * a_rs + int64_t(ak[l]) * a_cs;
                        b_off[l] = bi * b_bs + int64_t(bk[l]) * b_rs + (col0 + bn[l]) * b_cs;
                    }//-

                    T acc[RT][RT];
                    for (int i = 0; i < RT; ++i)
                        for (int j = 0; j < RT; ++j)
                            acc[i][j] = T(0);

                    const T *pa = a, *pb = b;
                    const int64_t a_step = int64_t(BK) * a_cs, b_step = int64_t(BK) * b_rs;
                    for (int64_t k0 = 0; k0 < K; k0 += BK, pa += a_step, pb += b_step) {
                        for (int l = 0; l < LA; ++l) {
                            as[ak[l]][am[l]] = (a_in[l] && k0 + ak[l] < K) ? pa[a_off[l]] : T(0);
                            bs[bk[l]][bn[l]] = (b_in[l] && k0 + bk[l] < K) ? pb[b_off[l]] : T(0);
                        }//--
                        sycl::group_barrier(it.get_group());

                        for (int k = 0; k < BK; ++k) {
                            T ra[RT], rb[RT];
                            for (int i = 0; i < RT; ++i)
                                ra[i] = as[k][ty + i * TS];
                            for (int j = 0; j < RT; ++j)
                                rb[j] = bs[k][tx + j * TS];
                            for (int i = 0; i < RT; ++i)
                                for (int j = 0; j < RT; ++j)
                                    acc[i][j] += ra[i] * rb[j];
                        }//--
                        sycl::group_barrier(it.get_group());
                    }//-

                    T *ob = o + bi * M * N;
                    for (int i = 0; i < RT; ++i) {
                        const int64_t row = row0 + ty + i * TS;
                        if (row >= M)
                            break;
                        for (int j = 0; j < RT; ++j) {
                            const int64_t col = col0 + tx + j * TS;
                            if (col < N)
                                ob[row * N + col] = acc[i][j];
                        }//--
                    }//-
                });
            });
        }//()


        /// the simple kernel: one output per thread, tiles of 16x16. it makes 16 times more groups than
        /// matmul_tiled: better when the output is too small to keep all the compute units busy
        template<typename T> void matmul_simple(sycl::queue &_q, const T *a, const T *b, T *o,
                                                int64_t batch, int64_t M, int64_t K, int64_t N,
                                                int64_t a_bs, int64_t a_rs, int64_t a_cs, bool a_by_col,
                                                int64_t b_bs, int64_t b_rs, int64_t b_cs, bool b_by_col)
        {
            constexpr size_t ts = 16;
            auto up = [](int64_t v){ return size_t((v + int64_t(ts) - 1) / int64_t(ts)) * ts; };
            sycl::nd_range<3> nd{sycl::range<3>(size_t(batch), up(M), up(N)), sycl::range<3>(1, ts, ts)};

            _q.submit([&](sycl::handler &h){
                sycl::local_accessor<T, 2> as{sycl::range<2>(ts, ts + 1), h};
                sycl::local_accessor<T, 2> bs{sycl::range<2>(ts, ts + 1), h};

                h.parallel_for(nd, [=](sycl::nd_item<3> it){
                    const int64_t bi   = int64_t(it.get_global_id(0));
                    const int64_t row0 = int64_t(it.get_group(1)) * int64_t(ts);
                    const int64_t col0 = int64_t(it.get_group(2)) * int64_t(ts);
                    const size_t  lr   = it.get_local_id(1);
                    const size_t  lc   = it.get_local_id(2);       // the fastest index: next threads

                    // the element of the tiles that this thread loads. by columns the roles of the threads are
                    // swapped, so next threads read next memory. the addresses are computed once: in the loop
                    // the pointers only move by a tile along K
                    const size_t am = a_by_col ? lc : lr, ak = a_by_col ? lr : lc;       // as[am][ak]
                    const size_t bk = b_by_col ? lc : lr, bn = b_by_col ? lr : lc;       // bs[bk][bn]
                    const bool a_in = row0 + int64_t(am) < M;
                    const bool b_in = col0 + int64_t(bn) < N;
                    const T *pa = a + bi * a_bs + (row0 + int64_t(am)) * a_rs + int64_t(ak) * a_cs;
                    const T *pb = b + bi * b_bs + int64_t(bk) * b_rs + (col0 + int64_t(bn)) * b_cs;
                    const int64_t a_step = int64_t(ts) * a_cs, b_step = int64_t(ts) * b_rs;
                    T acc = T(0);

                    for (int64_t t = 0; t < K; t += int64_t(ts), pa += a_step, pb += b_step) {
                        as[am][ak] = (a_in && t + int64_t(ak) < K) ? *pa : T(0);
                        bs[bk][bn] = (b_in && t + int64_t(bk) < K) ? *pb : T(0);
                        sycl::group_barrier(it.get_group());

                        for (size_t k = 0; k < ts; ++k)
                            acc += as[lr][k] * bs[k][lc];
                        sycl::group_barrier(it.get_group());
                    }//-

                    const int64_t row = row0 + int64_t(lr), col = col0 + int64_t(lc);
                    if (row < M && col < N)
                        o[bi * M * N + row * N + col] = acc;
                });
            });
        }//()

    }//{}


    /// (M,K)@(K,N) -> (M,N)  |  (B,M,K)@(B,K,N) -> (B,M,N)  |  (B,M,K)@(K,N) -> (B,M,N)
    /// register tiling (detail::matmul_tiled), or the simple kernel for small outputs. the inputs are read with their strides: a transposed view,
    /// a narrow or an expanded tensor is used as it is, without a contiguous copy
    template<typename T> tensor<T> matmul(const tensor<T> &_a, const tensor<T> &_b)
    {
        detail::same_context(_a, _b);
        EML_DL_CHECK(!(_a.rank() < 2 || _a.rank() > 3 || _b.rank() < 2 || _b.rank() > 3 || (_a.rank() == 2 && _b.rank() == 3)),
                     "matmul: shapes %s and %s", EML_SHAPE(_a.shape()), EML_SHAPE(_b.shape()));

        const int64_t batch = _a.rank() == 3 ? _a.size(0) : 1;
        const int64_t M = _a.size(-2), K = _a.size(-1);
        const int64_t N = _b.size(-1);
        EML_DL_CHECK(_b.size(-2) == K && (_b.rank() != 3 || _b.size(0) == batch),
                     "matmul: shapes %s and %s", EML_SHAPE(_a.shape()), EML_SHAPE(_b.shape()));

        shape_t out_shape = _a.rank() == 3 ? shape_t{batch, M, N} : shape_t{M, N};
        tensor<T> out = tensor<T>::empty(out_shape, _a.ctx());
        if (out.numel() == 0)
            return out;
        if (K == 0) {
            out.fill(T(0));
            return out;
        }

        // strides in elements: batch (0 = the same matrix for every batch), row, column
        const int64_t a_bs = _a.rank() == 3 ? _a.stride(0) : 0;
        const int64_t b_bs = _b.rank() == 3 ? _b.stride(0) : 0;
        // register tiling when there are enough tiles of 64x64 for all the compute units (a narrow output,
        // as the last layer of a classifier, would leave most of the device idle: the simple kernel then)
        const context &c = *_a.ctx();
        const bool big_groups = c.max_group_size() >= 256;
        const int64_t tile = big_groups ? 64 : 32;
        const int64_t tiles = batch * ((M + tile - 1) / tile) * ((N + tile - 1) / tile);
        if (tiles < int64_t(c.compute_units()))
            detail::matmul_simple<T>(_a.queue(), _a.data(), _b.data(), out.data(), batch, M, K, N,
                                     a_bs, _a.stride(-2), _a.stride(-1), is_transposed(_a),
                                     b_bs, _b.stride(-2), _b.stride(-1), is_transposed(_b));
        else if (big_groups)
            detail::matmul_tiled<T, 16>(_a.queue(), _a.data(), _b.data(), out.data(), batch, M, K, N,
                                        a_bs, _a.stride(-2), _a.stride(-1), is_transposed(_a),
                                        b_bs, _b.stride(-2), _b.stride(-1), is_transposed(_b));
        else
            detail::matmul_tiled<T, 8>(_a.queue(), _a.data(), _b.data(), out.data(), batch, M, K, N,
                                       a_bs, _a.stride(-2), _a.stride(-1), is_transposed(_a),
                                       b_bs, _b.stride(-2), _b.stride(-1), is_transposed(_b));
        return out;
    }//()




//======================================================================================================================
//----SUM TO A SHAPE  (the gradient of broadcasting)
//======================================================================================================================

    /// sums _g over the dimensions that broadcasting added or repeated, so that the result has the shape _shape
    /// (the shape _shape must be broadcastable to the shape of _g)
    template<typename T> tensor<T> sum_to(const tensor<T> &_g, const shape_t &_shape)
    {
        if (_g.shape() == _shape)
            return _g;

        const int extra = _g.rank() - int(_shape.size());
        EML_DL_CHECK(extra >= 0, "sum_to: %s -> %s", EML_SHAPE(_g.shape()), EML_SHAPE(_shape));

        tensor<T> r = _g;
        for (int i = 0; i < extra; ++i)
            r = sum(r, 0, false);
        for (int d = 0; d < r.rank(); ++d) {
            if (_shape[size_t(d)] == r.size(d))
                continue;
            EML_DL_CHECK(_shape[size_t(d)] == 1, "sum_to: %s -> %s", EML_SHAPE(_g.shape()), EML_SHAPE(_shape));
            r = sum(r, d, true);
        }//-
        return r;
    }//()




//======================================================================================================================
//----ONE HOT
//======================================================================================================================

    /// _index of shape S -> tensor of shape S + (classes) with 1 at the index and 0 elsewhere.
    /// an index out of [0, classes) gives a row of zeros
    template<typename T> tensor<T> one_hot(const tensor<int64_t> &_index, int64_t _classes)
    {
        shape_t shape = _index.shape();
        shape.push_back(_classes);
        tensor<T> out = tensor<T>::empty(shape, _index.ctx());
        if (out.numel() == 0)
            return out;

        tensor<int64_t> ci = _index.contiguous();
        const int64_t *idx = ci.data();
        T *o = out.data();
        ci.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> i){
            int64_t k = int64_t(i[0]);
            o[i] = idx[k / _classes] == k % _classes ? T(1) : T(0);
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
        array_t<T> a = _a.to_host();
        array_t<T> b = _b.to_host();
        for (size_t i = 0; i < a.size(); ++i) {
            T d = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
            T m = b[i] < T(0) ? -b[i] : b[i];
            if (!(d <= _atol + _rtol * m))
                return false;
        }//-
        return true;
    }//()



}//{}

#endif //EDERA_MATH_DL_TENSOR_OPS_H
