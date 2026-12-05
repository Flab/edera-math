//
// Created by Fabio Gagliardi on 12/5/2026.
//
// layout of a tensor in memory and the indexing of strided tensors in the kernels
//
//  an element-wise kernel on a tensor that is not contiguous (a transposed view, a broadcast operand) has to
//  find, for the element number i, its position in the memory of every operand. done naively it costs
//  a 64-bit division and modulo for every dimension of every operand: emulated in software on the GPUs,
//  and with the arrays of the layout indexed at run time (out of the registers). here instead:
//
//   - the dimensions that every operand can see as one are merged on the host, before the launch: a
//     contiguous or a transposed tensor becomes 1D, a broadcast bias add 2D. dimensions of size 1 vanish
//   - the division is a multiplication and a shift by a "magic number" computed on the host (32 bit)
//   - the kernel is specialized for the rank (1, 2, 3, any): the loops unroll, the arrays stay in registers
//
//  tensors with 2^31 elements or more use the general 64-bit path
//

#ifndef EDERA_MATH_DL_INDEXING_H
#define EDERA_MATH_DL_INDEXING_H

#include "eml/dl/core.h"

#include <sycl/sycl.hpp>

#include <cstdint>



namespace eml::dl{



//======================================================================================================================
//----LAYOUT  (it goes into the kernels: trivially copyable, fixed max rank)
//======================================================================================================================

    struct layout
    {
        int32_t rank = 0;
        int64_t dims   [max_rank] = {};
        int64_t strides[max_rank] = {};
        int64_t offset = 0;     ///< in elements, from the start of the storage


        static layout contiguous(const shape_t &_shape)
        {
            layout l;
            l.rank = int32_t(_shape.size());
            int64_t s = 1;
            for (int d = l.rank - 1; d >= 0; --d) {
                EML_DL_CHECK(_shape[size_t(d)] >= 0, "negative dimension in the shape %s", EML_SHAPE(_shape));
                l.dims[d]    = _shape[size_t(d)];
                l.strides[d] = s;
                s *= _shape[size_t(d)];
            }//-
            return l;
        }//()


        int64_t numel() const
        {
            int64_t n = 1;
            for (int d = 0; d < rank; ++d)
                n *= dims[d];
            return n;
        }//()


        bool is_contiguous() const
        {
            int64_t s = 1;
            for (int d = rank - 1; d >= 0; --d) {
                if (dims[d] != 1 && strides[d] != s)
                    return false;
                s *= dims[d];
            }//-
            return true;
        }//()


        shape_t shape() const
        {
            return shape_t(dims, size_t(rank));
        }//()


        /// position in the storage of the element number _i (in row-major order): usable in the kernels
        int64_t offset_of(int64_t _i) const
        {
            int64_t off = offset;
            for (int d = rank - 1; d >= 0; --d) {
                off += (_i % dims[d]) * strides[d];
                _i  /=  dims[d];
            }//-
            return off;
        }//()
    };//[]





//======================================================================================================================
//----STRIDED INDEXING  (fast division, merged dimensions, kernels for each rank)
//======================================================================================================================

    namespace detail {

        /// division by a divisor fixed on the host, numerator and divisor below 2^31:
        /// n / d = (mulhi(n, m) + n) >> s, with m and s computed once (the method of Granlund and Montgomery)
        struct int_divider
        {
            uint32_t d = 1;
            uint32_t m = 1;
            uint32_t s = 0;

            int_divider() = default;

            explicit int_divider(uint32_t _d)
                :d{_d}
            {
                while ((uint64_t(1) << s) < uint64_t(_d))
                    ++s;
                m = uint32_t(((uint64_t(1) << 32) * ((uint64_t(1) << s) - _d)) / _d + 1);
            }//()

            uint32_t div(uint32_t _n) const
            {
                uint32_t t = uint32_t((uint64_t(_n) * m) >> 32);
                return uint32_t((uint64_t(t) + _n) >> s);
            }//()
        };//[]


        /// positions in memory of the same element in N tensors
        template<int N> struct offsets
        {
            int64_t v[N];
        };//[]


        /// N tensors with the same dimensions (the operands, already expanded to the shape of the result)
        /// walked together in row-major order. the dimensions are merged and stored from the innermost
        /// (index 0) to the outermost
        template<int N> struct strided_plan
        {
            int32_t     rank = 0;               ///< after the merge, at least 1
            int64_t     numel = 1;
            bool        fast = true;            ///< 32-bit indexing (fewer than 2^31 elements)
            int64_t     sizes   [max_rank] = {};
            int_divider dividers[max_rank] = {};
            int64_t     strides [N][max_rank] = {};
            int64_t     starts  [N] = {};       ///< the offset of every layout

            /// the positions of the element number _i, 32-bit: R is the rank, or max_rank for any rank
            template<int R> offsets<N> at(uint32_t _i) const
            {
                offsets<N> o;
                for (int k = 0; k < N; ++k)
                    o.v[k] = starts[k];

                if constexpr (R < max_rank) {
#pragma unroll
                    for (int d = 0; d < R - 1; ++d) {
                        uint32_t q = dividers[d].div(_i);
                        int64_t  r = int64_t(_i - q * dividers[d].d);
                        for (int k = 0; k < N; ++k)
                            o.v[k] += r * strides[k][d];
                        _i = q;
                    }//-
                    for (int k = 0; k < N; ++k)
                        o.v[k] += int64_t(_i) * strides[k][R - 1];
                } else {
#pragma unroll
                    for (int d = 0; d < max_rank; ++d) {
                        if (d >= rank)
                            break;
                        uint32_t q = dividers[d].div(_i);
                        int64_t  r = int64_t(_i - q * dividers[d].d);
                        for (int k = 0; k < N; ++k)
                            o.v[k] += r * strides[k][d];
                        _i = q;
                    }//-
                }
                return o;
            }//()

            /// the same with 64-bit divisions: only for the tensors with 2^31 elements or more
            offsets<N> at64(int64_t _i) const
            {
                offsets<N> o;
                for (int k = 0; k < N; ++k)
                    o.v[k] = starts[k];
#pragma unroll
                for (int d = 0; d < max_rank; ++d) {
                    if (d >= rank)
                        break;
                    int64_t r = _i % sizes[d];
                    for (int k = 0; k < N; ++k)
                        o.v[k] += r * strides[k][d];
                    _i /= sizes[d];
                }//-
                return o;
            }//()
        };//[]


        /// the plan for N layouts with the same dimensions. two next dimensions become one when, for every
        /// layout, the stride of the outer one is the stride of the inner one times its size
        template<int N> strided_plan<N> make_plan(const layout *const (&_ls)[N])
        {
            strided_plan<N> p;
            const layout &l0 = *_ls[0];
            for (int k = 0; k < N; ++k) {
                EML_DL_CHECK(_ls[k]->rank == l0.rank, "strided indexing: different ranks");
                for (int d = 0; d < l0.rank; ++d)
                    EML_DL_CHECK(_ls[k]->dims[d] == l0.dims[d], "strided indexing: different dimensions");
                p.starts[k] = _ls[k]->offset;
            }//-

            int r = 0;
            for (int d = l0.rank - 1; d >= 0; --d) {
                const int64_t n = l0.dims[d];
                p.numel *= n;
                if (n == 1)
                    continue;
                bool merge = r > 0;
                for (int k = 0; k < N && merge; ++k)
                    merge = _ls[k]->strides[d] == p.strides[k][r - 1] * p.sizes[r - 1];
                if (merge) {
                    p.sizes[r - 1] *= n;
                } else {
                    p.sizes[r] = n;
                    for (int k = 0; k < N; ++k)
                        p.strides[k][r] = _ls[k]->strides[d];
                    ++r;
                }
            }//-
            if (r == 0) {                       // one element (or none)
                p.sizes[0] = 1;
                r = 1;
            }
            p.rank = r;

            p.fast = p.numel < (int64_t(1) << 31);
            if (p.fast && p.numel > 0)                  // no element: no division (a size can be 0)
                for (int d = 0; d < r; ++d)
                    p.dividers[d] = int_divider{uint32_t(p.sizes[d])};
            return p;
        }//()


        /// f(i, offsets) for every element i (row-major) of the N tensors of the plan
        template<int N, typename F> void for_each_strided(sycl::queue &_q, const strided_plan<N> &_p, F _f)
        {
            if (_p.numel == 0)
                return;
            const sycl::range<1> range{size_t(_p.numel)};
            const strided_plan<N> p = _p;
            if (!p.fast) {
                _q.parallel_for(range, [=](sycl::id<1> i){ _f(int64_t(i[0]), p.at64(int64_t(i[0]))); });
                return;
            }
            switch (p.rank) {
                case 1:  _q.parallel_for(range, [=](sycl::id<1> i){ _f(int64_t(i[0]), p.template at<1>(uint32_t(i[0]))); }); break;
                case 2:  _q.parallel_for(range, [=](sycl::id<1> i){ _f(int64_t(i[0]), p.template at<2>(uint32_t(i[0]))); }); break;
                case 3:  _q.parallel_for(range, [=](sycl::id<1> i){ _f(int64_t(i[0]), p.template at<3>(uint32_t(i[0]))); }); break;
                default: _q.parallel_for(range, [=](sycl::id<1> i){ _f(int64_t(i[0]), p.template at<max_rank>(uint32_t(i[0]))); }); break;
            }
        }//()

    }//{}



}//{}

#endif //EDERA_MATH_DL_INDEXING_H
