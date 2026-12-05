//
// Created by Fabio Gagliardi on 12/4/2026.
//
// kernels for the 2D convolution and the max pooling (tensor level, no autograd)
//
//  - the convolution is im2col + matmul: every output pixel becomes a row with all the input values
//    under the kernel, then one matmul with the weights does all the products
//  - the backward kernels have one work-item for each INPUT element, that sums the contributions:
//    no atomics are needed
//  - the images are NCHW: (batch, channels, height, width)
//  - the kernels split the index of their element into (image, channel, row, column) with the fast 32-bit
//    division of indexing.h (detail::int_divider); 64-bit divisions only for tensors with 2^31 elements or more
//

#ifndef EDERA_MATH_DL_CONV_OPS_H
#define EDERA_MATH_DL_CONV_OPS_H

#include "eml/dl/tensor_ops.h"

#include <limits>
#include <type_traits>



namespace eml::dl{



//======================================================================================================================
//----GEOMETRY
//======================================================================================================================

    /// sizes of a 2D window operation (convolution or pooling) on NCHW images
    struct conv2d_geometry
    {
        int64_t n = 0, c = 0, h = 0, w = 0;     ///< input
        int64_t kh = 1, kw = 1;                 ///< kernel
        int64_t stride = 1, padding = 0, dilation = 1;
        int64_t oh = 0, ow = 0;                 ///< output

        conv2d_geometry() = default;

        conv2d_geometry(const shape_t &_input, int64_t _kh, int64_t _kw, int64_t _stride, int64_t _padding,
                        int64_t _dilation = 1)
            :kh{_kh}, kw{_kw}, stride{_stride}, padding{_padding}, dilation{_dilation}
        {
            EML_DL_CHECK(_input.size() == 4, "2D window operation on %s, NCHW expected", EML_SHAPE(_input));
            EML_DL_CHECK(_kh > 0 && _kw > 0 && _stride > 0 && _padding >= 0 && _dilation > 0,
                         "wrong kernel %lldx%lld, stride %lld, padding %lld or dilation %lld",
                         (long long)_kh, (long long)_kw, (long long)_stride, (long long)_padding, (long long)_dilation);
            n = _input[0]; c = _input[1]; h = _input[2]; w = _input[3];
            oh = (h + 2 * padding - dilation * (kh - 1) - 1) / stride + 1;
            ow = (w + 2 * padding - dilation * (kw - 1) - 1) / stride + 1;
            EML_DL_CHECK(oh > 0 && ow > 0, "the kernel is larger than the padded input %s", EML_SHAPE(_input));
        }//()
    };//[]




    namespace detail {

        /// a divisor fixed on the host: n / d and n % d of a non-negative n. Fast: 32 bit with a magic number
        template<bool Fast> struct conv_divider;

        template<> struct conv_divider<true>
        {
            int_divider dv;
            int32_t     d = 1;

            conv_divider() = default;
            explicit conv_divider(int64_t _d) :dv{uint32_t(_d)}, d{int32_t(_d)} {}

            int32_t div(int32_t _n) const { return int32_t(dv.div(uint32_t(_n))); }
        };//[]

        template<> struct conv_divider<false>
        {
            int64_t d = 1;

            conv_divider() = default;
            explicit conv_divider(int64_t _d) :d{_d} {}

            int64_t div(int64_t _n) const { return _n / d; }
        };//[]


        /// the geometry as it goes into the kernels: integers of the index type I and the dividers
        template<bool Fast> struct conv_kernel_geometry
        {
            using I   = std::conditional_t<Fast, int32_t, int64_t>;
            using div = conv_divider<Fast>;

            I c, h, w, kh, kw, stride, padding, dilation, oh, ow, cols;
            div by_c, by_h, by_w, by_kh, by_kw, by_oh, by_ow, by_cols, by_stride;

            explicit conv_kernel_geometry(const conv2d_geometry &_g)
                :c{I(_g.c)}, h{I(_g.h)}, w{I(_g.w)}, kh{I(_g.kh)}, kw{I(_g.kw)}
                ,stride{I(_g.stride)}, padding{I(_g.padding)}, dilation{I(_g.dilation)}
                ,oh{I(_g.oh)}, ow{I(_g.ow)}, cols{I(_g.c * _g.kh * _g.kw)}
                ,by_c{_g.c}, by_h{_g.h}, by_w{_g.w}, by_kh{_g.kh}, by_kw{_g.kw}
                ,by_oh{_g.oh}, by_ow{_g.ow}, by_cols{_g.c * _g.kh * _g.kw}, by_stride{_g.stride}
            {}//()
        };//[]


        /// 32-bit indexing is enough: every index and every intermediate value below 2^31
        inline bool conv_fast(const conv2d_geometry &_g)
        {
            const int64_t limit = int64_t(1) << 31;
            const int64_t input = _g.n * _g.c * _g.h * _g.w;
            const int64_t cols  = _g.n * _g.oh * _g.ow * _g.c * _g.kh * _g.kw;       // im2col
            const int64_t reach = max_of(_g.h, _g.w) + 2 * _g.padding + _g.dilation * max_of(_g.kh, _g.kw) * _g.stride;
            return input < limit && cols < limit && reach < limit && _g.n > 0 && _g.c > 0 && _g.kh * _g.kw > 0 &&
                   _g.oh > 0 && _g.ow > 0 && _g.h > 0 && _g.w > 0;
        }//()

    }//{}




//======================================================================================================================
//----IM2COL
//======================================================================================================================

    /// (N, C, H, W) -> (N * OH * OW, C * KH * KW): row = output pixel, column = (channel, kernel row, kernel column).
    /// the values outside the image (padding) are 0
    template<typename T> tensor<T> im2col(const tensor<T> &_x, const conv2d_geometry &_g)
    {
        tensor<T> cx = _x.contiguous();
        const int64_t cols = _g.c * _g.kh * _g.kw;
        tensor<T> out = tensor<T>::empty({_g.n * _g.oh * _g.ow, cols}, cx.ctx());
        if (out.numel() == 0)
            return out;

        const T *x = cx.data();
        T *o = out.data();
        auto run = [&](auto _fast){
            constexpr bool Fast = decltype(_fast)::value;
            using I = typename detail::conv_kernel_geometry<Fast>::I;
            const detail::conv_kernel_geometry<Fast> g{_g};
            cx.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> it){
                const I k   = I(it[0]);
                const I row = g.by_cols.div(k);
                const I col = k - row * g.cols;
                I t = g.by_kw.div(col);
                const I kx = col - t * g.kw;
                const I ci = g.by_kh.div(t);
                const I ky = t - ci * g.kh;
                t = g.by_ow.div(row);
                const I ox = row - t * g.ow;
                const I ni = g.by_oh.div(t);
                const I oy = t - ni * g.oh;

                const I iy = oy * g.stride - g.padding + ky * g.dilation;
                const I ix = ox * g.stride - g.padding + kx * g.dilation;
                const bool in = iy >= 0 && iy < g.h && ix >= 0 && ix < g.w;
                o[k] = in ? x[((ni * g.c + ci) * g.h + iy) * g.w + ix] : T(0);
            });
        };
        if (detail::conv_fast(_g))
            run(std::true_type{});
        else
            run(std::false_type{});
        return out;
    }//()


    /// the gradient of im2col: (N * OH * OW, C * KH * KW) -> (N, C, H, W), the overlapping values are summed
    template<typename T> tensor<T> col2im(const tensor<T> &_cols, const conv2d_geometry &_g)
    {
        tensor<T> cc = _cols.contiguous();
        tensor<T> out = tensor<T>::empty({_g.n, _g.c, _g.h, _g.w}, cc.ctx());
        if (out.numel() == 0)
            return out;

        const T *src = cc.data();
        T *o = out.data();
        auto run = [&](auto _fast){
            constexpr bool Fast = decltype(_fast)::value;
            using I = typename detail::conv_kernel_geometry<Fast>::I;
            const detail::conv_kernel_geometry<Fast> g{_g};
            cc.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> it){
                const I k = I(it[0]);
                I t = g.by_w.div(k);
                const I ix = k - t * g.w;
                I t2 = g.by_h.div(t);
                const I iy = t - t2 * g.h;
                const I ni = g.by_c.div(t2);
                const I ci = t2 - ni * g.c;

                T acc = T(0);
                for (I ky = 0; ky < g.kh; ++ky) {
                    const I ty = iy + g.padding - ky * g.dilation;         // = oy * stride
                    if (ty < 0)
                        continue;
                    const I oy = g.by_stride.div(ty);
                    if (oy * g.stride != ty || oy >= g.oh)
                        continue;
                    for (I kx = 0; kx < g.kw; ++kx) {
                        const I tx = ix + g.padding - kx * g.dilation;
                        if (tx < 0)
                            continue;
                        const I ox = g.by_stride.div(tx);
                        if (ox * g.stride != tx || ox >= g.ow)
                            continue;
                        const I row = (ni * g.oh + oy) * g.ow + ox;
                        const I col = (ci * g.kh + ky) * g.kw + kx;
                        acc += src[row * g.cols + col];
                    }//--
                }//-
                o[k] = acc;
            });
        };
        if (detail::conv_fast(_g))
            run(std::true_type{});
        else
            run(std::false_type{});
        return out;
    }//()




//======================================================================================================================
//----MAX POOLING
//======================================================================================================================

    /// (N, C, H, W) -> (N, C, OH, OW); _index gets, for every output, the position iy * W + ix of the max
    /// (the padding counts as -infinity)
    template<typename T> tensor<T> max_pool2d(const tensor<T> &_x, const conv2d_geometry &_g, tensor<int64_t> &_index)
    {
        tensor<T> cx = _x.contiguous();
        tensor<T> out = tensor<T>::empty({_g.n, _g.c, _g.oh, _g.ow}, cx.ctx());
        _index = tensor<int64_t>::empty(out.shape(), cx.ctx());
        if (out.numel() == 0)
            return out;

        const T *x = cx.data();
        T *o = out.data();
        int64_t *idx = _index.data();
        auto run = [&](auto _fast){
            constexpr bool Fast = decltype(_fast)::value;
            using I = typename detail::conv_kernel_geometry<Fast>::I;
            const detail::conv_kernel_geometry<Fast> g{_g};
            cx.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> it){
                const I k = I(it[0]);
                I t = g.by_ow.div(k);
                const I ox = k - t * g.ow;
                const I nc = g.by_oh.div(t);           // image and channel together
                const I oy = t - nc * g.oh;
                const T *plane = x + int64_t(nc) * g.h * g.w;

                T best = std::numeric_limits<T>::lowest();
                I best_i = -1;
                for (I ky = 0; ky < g.kh; ++ky) {
                    const I iy = oy * g.stride - g.padding + ky * g.dilation;
                    if (iy < 0 || iy >= g.h)
                        continue;
                    for (I kx = 0; kx < g.kw; ++kx) {
                        const I ix = ox * g.stride - g.padding + kx * g.dilation;
                        if (ix < 0 || ix >= g.w)
                            continue;
                        const T v = plane[iy * g.w + ix];
                        if (best_i < 0 || v > best) {
                            best = v;
                            best_i = iy * g.w + ix;
                        }
                    }//--
                }//-
                o[k] = best;
                idx[k] = int64_t(best_i);
            });
        };
        if (detail::conv_fast(_g))
            run(std::true_type{});
        else
            run(std::false_type{});
        return out;
    }//()


    /// the gradient of max_pool2d: every input element sums the gradients of the windows where it was the max
    template<typename T> tensor<T> max_pool2d_backward(const tensor<T> &_grad, const tensor<int64_t> &_index,
                                                       const conv2d_geometry &_g)
    {
        tensor<T> cg = _grad.contiguous();
        tensor<int64_t> ci = _index.contiguous();
        tensor<T> out = tensor<T>::empty({_g.n, _g.c, _g.h, _g.w}, cg.ctx());
        if (out.numel() == 0)
            return out;

        const T *gr = cg.data();
        const int64_t *idx = ci.data();
        T *o = out.data();
        auto run = [&](auto _fast){
            constexpr bool Fast = decltype(_fast)::value;
            using I = typename detail::conv_kernel_geometry<Fast>::I;
            const detail::conv_kernel_geometry<Fast> g{_g};
            cg.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> it){
                const I k = I(it[0]);
                I t = g.by_w.div(k);
                const I ix = k - t * g.w;
                const I nc = g.by_h.div(t);
                const I iy = t - nc * g.h;
                const I pos = iy * g.w + ix;
                const T       *gp = gr  + int64_t(nc) * g.oh * g.ow;
                const int64_t *ip = idx + int64_t(nc) * g.oh * g.ow;

                T acc = T(0);
                for (I ky = 0; ky < g.kh; ++ky) {
                    const I ty = iy + g.padding - ky * g.dilation;
                    if (ty < 0)
                        continue;
                    const I oy = g.by_stride.div(ty);
                    if (oy * g.stride != ty || oy >= g.oh)
                        continue;
                    for (I kx = 0; kx < g.kw; ++kx) {
                        const I tx = ix + g.padding - kx * g.dilation;
                        if (tx < 0)
                            continue;
                        const I ox = g.by_stride.div(tx);
                        if (ox * g.stride != tx || ox >= g.ow)
                            continue;
                        const I o_i = oy * g.ow + ox;
                        if (ip[o_i] == int64_t(pos))
                            acc += gp[o_i];
                    }//--
                }//-
                o[k] = acc;
            });
        };
        if (detail::conv_fast(_g))
            run(std::true_type{});
        else
            run(std::false_type{});
        return out;
    }//()



}//{}

#endif //EDERA_MATH_DL_CONV_OPS_H
