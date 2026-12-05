//
// Created by Fabio Gagliardi on 12/2/2026.
//
// n-dimensional tensor on a SYCL device (AdaptiveCpp)
//
//  - the copy of a tensor shares the memory (like PyTorch): clone() makes a real copy
//  - reshape (when contiguous), transpose, permute, narrow, unsqueeze, squeeze are views: no copy
//  - the operations are asynchronous on the in-order queue of the context:
//    to_host() and item() wait for the result
//  - a wrong argument (shape, dimension, index) prints a message and aborts
//

#ifndef EDERA_MATH_DL_TENSOR_H
#define EDERA_MATH_DL_TENSOR_H

#include "eml/dl/context.h"
#include "eml/dl/indexing.h"

#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <utility>



namespace eml::dl{



    inline int normalize_dim(int _dim, int _rank)
    {
        int d = _dim < 0 ? _dim + _rank : _dim;
        EML_DL_CHECK(d >= 0 && d < _rank, "dimension %d out of range for rank %d", _dim, _rank);
        return d;
    }//()




//======================================================================================================================
//----STORAGE  (a block of the caching allocator)
//======================================================================================================================

    class storage : public ref_counted
    {
    public:
        storage(context_ptr _ctx, size_t _bytes)
            :m_ctx{std::move(_ctx)}
            ,m_ptr{m_ctx->allocator().allocate(_bytes)}
            ,m_bytes{_bytes}
        {}//()

        storage(const storage&) = delete;
        storage& operator =(const storage&) = delete;

        ~storage()
        {
            m_ctx->allocator().deallocate(m_ptr, m_bytes);
        }//()

        void*              data()  const { return m_ptr; }
        size_t             bytes() const { return m_bytes; }
        const context_ptr& ctx()   const { return m_ctx; }

    private:
        context_ptr m_ctx;
        void*       m_ptr;
        size_t      m_bytes;
    };//[]




//======================================================================================================================
//----RANDOM  (counter based: the same seed gives the same values on every device)
//======================================================================================================================

    namespace detail{

        /// uniform in [0, 1)
        template<typename T> inline T uniform01(uint64_t _seed, uint64_t _i)
        {
            uint64_t h = splitmix64(_seed ^ splitmix64(_i));
            // as many bits as the mantissa: with more bits a float can be rounded to 1
            if constexpr (sizeof(T) == 4)
                return T(h >> 40) * T(1.0 / 16777216.0);           // 24 bits
            else
                return T(h >> 11) * T(1.0 / 9007199254740992.0);   // 53 bits
        }//()

    }//{}




//======================================================================================================================
//----TENSOR
//======================================================================================================================

    template<typename T>
    class tensor
    {
        static_assert(std::is_arithmetic_v<T>, "eml::dl::tensor: arithmetic types only");

    public:
        using value_type = T;

        tensor() = default;


    //----CREATION

        static tensor empty(const shape_t &_shape, const context_ptr &_ctx = default_context())
        {
            tensor t;
            t.m_layout  = layout::contiguous(_shape);
            t.m_storage = make_ref<storage>(_ctx, size_t(t.m_layout.numel()) * sizeof(T));
            return t;
        }//()

        static tensor full(const shape_t &_shape, T _value, const context_ptr &_ctx = default_context())
        {
            tensor t = empty(_shape, _ctx);
            t.fill(_value);
            return t;
        }//()

        static tensor zeros(const shape_t &_shape, const context_ptr &_ctx = default_context())
        {
            return full(_shape, T(0), _ctx);
        }//()

        static tensor ones(const shape_t &_shape, const context_ptr &_ctx = default_context())
        {
            return full(_shape, T(1), _ctx);
        }//()

        /// rank 0 tensor
        static tensor scalar(T _value, const context_ptr &_ctx = default_context())
        {
            return full({}, _value, _ctx);
        }//()

        /// copies _n host values (row-major): waits for the copy
        static tensor from_host(const T *_values, size_t _n, const shape_t &_shape,
                                const context_ptr &_ctx = default_context())
        {
            tensor t = empty(_shape, _ctx);
            EML_DL_CHECK(size_t(t.numel()) == _n, "from_host: %zu values for the shape %s", _n, EML_SHAPE(_shape));
            if (_n > 0)
                t.queue().memcpy(t.data(), _values, _n * sizeof(T)).wait();
            return t;
        }//()

        static tensor from_host(const array_t<T> &_values, const shape_t &_shape,
                                const context_ptr &_ctx = default_context())
        {
            return from_host(_values.data(), _values.size(), _shape, _ctx);
        }//()

        static tensor from_host(std::initializer_list<T> _values, const shape_t &_shape,
                                const context_ptr &_ctx = default_context())
        {
            return from_host(_values.begin(), _values.size(), _shape, _ctx);
        }//()

        /// 0, 1, ..., n-1
        static tensor arange(int64_t _n, const context_ptr &_ctx = default_context())
        {
            tensor t = empty({_n}, _ctx);
            T *p = t.data();
            if (_n > 0)
                t.queue().parallel_for(sycl::range<1>(size_t(_n)), [=](sycl::id<1> i){ p[i] = T(i[0]); });
            return t;
        }//()

        /// uniform in [lo, hi)
        static tensor uniform(const shape_t &_shape, T _lo, T _hi, uint64_t _seed,
                              const context_ptr &_ctx = default_context())
        {
            static_assert(std::is_floating_point_v<T>, "uniform: floating point only");
            tensor t = empty(_shape, _ctx);
            T *p = t.data();
            if (t.numel() > 0)
                t.queue().parallel_for(sycl::range<1>(size_t(t.numel())), [=](sycl::id<1> i){
                    p[i] = _lo + (_hi - _lo) * detail::uniform01<T>(_seed, i[0]);
                });
            return t;
        }//()

        /// normal distribution (Box-Muller)
        static tensor normal(const shape_t &_shape, T _mean, T _stddev, uint64_t _seed,
                             const context_ptr &_ctx = default_context())
        {
            static_assert(std::is_floating_point_v<T>, "normal: floating point only");
            tensor t = empty(_shape, _ctx);
            T *p = t.data();
            if (t.numel() > 0)
                t.queue().parallel_for(sycl::range<1>(size_t(t.numel())), [=](sycl::id<1> i){
                    T u1 = T(1) - detail::uniform01<T>(_seed, 2 * i[0]);       // (0, 1]: log is finite
                    T u2 = detail::uniform01<T>(_seed, 2 * i[0] + 1);
                    T r  = sycl::sqrt(T(-2) * sycl::log(u1));
                    p[i] = _mean + _stddev * r * sycl::cos(T(6.283185307179586) * u2);
                });
            return t;
        }//()


    //----INFO

        bool    defined()       const { return bool(m_storage); }
        int     rank()          const { return m_layout.rank; }
        int64_t numel()         const { return m_layout.numel(); }
        shape_t shape()         const { return m_layout.shape(); }
        bool    is_contiguous() const { return m_layout.is_contiguous(); }

        int64_t size  (int _dim) const { return m_layout.dims   [normalize_dim(_dim, rank())]; }
        int64_t stride(int _dim) const { return m_layout.strides[normalize_dim(_dim, rank())]; }

        const layout& get_layout() const { return m_layout; }

        /// start of the storage: the kernels add the offsets of detail::strided_plan
        T* base() const { return static_cast<T*>(check()->data()); }

        /// first element (for contiguous tensors it is the whole data)
        T* data() const { return base() + m_layout.offset; }

        const context_ptr& ctx()   const { return check()->ctx(); }
        sycl::queue&       queue() const { return check()->ctx()->queue(); }

        /// true if the two tensors use the same memory
        bool shares_storage(const tensor &_o) const { return m_storage == _o.m_storage; }


    //----DATA

        tensor& fill(T _value)
        {
            if (numel() == 0)
                return *this;
            if (is_contiguous()) {
                queue().fill(data(), _value, size_t(numel()));
            } else {
                T *b = base();
                const layout *ls[1] = {&m_layout};
                detail::for_each_strided(queue(), detail::make_plan(ls), [=](int64_t, const detail::offsets<1> &o){
                    b[o.v[0]] = _value;
                });
            }
            return *this;
        }//()


        /// copies the values of _src (same shape, any layout, same context)
        tensor& copy_(const tensor &_src)
        {
            EML_DL_CHECK(_src.shape() == shape(), "copy_: shape %s instead of %s",
                         EML_SHAPE(_src.shape()), EML_SHAPE(shape()));
            EML_DL_CHECK(_src.ctx() == ctx(), "copy_: different contexts, use to()");
            if (numel() == 0)
                return *this;

            if (is_contiguous() && _src.is_contiguous()) {
                queue().memcpy(data(), _src.data(), size_t(numel()) * sizeof(T));
            } else {
                T *d = base();
                const T *s = _src.base();
                const layout *ls[2] = {&m_layout, &_src.m_layout};
                detail::for_each_strided(queue(), detail::make_plan(ls), [=](int64_t, const detail::offsets<2> &o){
                    d[o.v[0]] = s[o.v[1]];
                });
            }
            return *this;
        }//()


        tensor clone() const
        {
            tensor t = empty(shape(), ctx());
            t.copy_(*this);
            return t;
        }//()

        /// itself if already contiguous, otherwise a contiguous copy
        tensor contiguous() const
        {
            return is_contiguous() ? *this : clone();
        }//()


        /// the values in row-major order: waits
        array_t<T> to_host() const
        {
            tensor c = contiguous();
            const size_t n = size_t(c.numel());
            array_t<T> v = filled_array<T>(n);
            if (n > 0)
                c.queue().memcpy(v.data(), c.data(), n * sizeof(T)).wait();
            else
                c.queue().wait();
            return v;
        }//()

        /// the value of a tensor with one element: waits
        T item() const
        {
            EML_DL_CHECK(numel() == 1, "item: the tensor has %lld elements", (long long)numel());
            T v{};
            queue().memcpy(&v, data(), sizeof(T)).wait();
            return v;
        }//()

        /// copy on another device (through the host)
        tensor to(const context_ptr &_ctx) const
        {
            if (_ctx == ctx())
                return *this;
            return from_host(to_host(), shape(), _ctx);
        }//()


    //----VIEWS

        /// one dimension can be -1; it is a view if the tensor is contiguous
        tensor reshape(shape_t _shape) const
        {
            int64_t known = 1;
            int infer = -1;
            for (size_t i = 0; i < _shape.size(); ++i) {
                if (_shape[i] == -1) {
                    EML_DL_CHECK(infer < 0, "reshape: more than one -1 in %s", EML_SHAPE(_shape));
                    infer = int(i);
                } else {
                    known *= _shape[i];
                }
            }//-
            if (infer >= 0 && known != 0)
                _shape[size_t(infer)] = numel() / known;

            layout nl = layout::contiguous(_shape);
            EML_DL_CHECK(nl.numel() == numel(), "reshape: %s cannot become %s", EML_SHAPE(shape()), EML_SHAPE(_shape));

            tensor c = contiguous();
            nl.offset = c.m_layout.offset;
            c.m_layout = nl;
            return c;
        }//()

        /// alias of reshape
        tensor view(const shape_t &_shape) const { return reshape(_shape); }

        tensor flatten() const { return reshape({numel()}); }


        tensor transpose(int _d0, int _d1) const
        {
            tensor t = *this;
            int a = normalize_dim(_d0, rank());
            int b = normalize_dim(_d1, rank());
            std::swap(t.m_layout.dims[a],    t.m_layout.dims[b]);
            std::swap(t.m_layout.strides[a], t.m_layout.strides[b]);
            return t;
        }//()

        /// transpose of the last two dimensions
        tensor t() const
        {
            EML_DL_CHECK(rank() >= 2, "t: rank %d less than 2", rank());
            return transpose(-2, -1);
        }//()


        /// _order[i] is the old dimension that goes in position i
        tensor permute(const int *_order, int _n) const
        {
            EML_DL_CHECK(_n == rank(), "permute: %d dimensions for a tensor of rank %d", _n, rank());

            tensor t = *this;
            bool used[max_rank] = {};
            for (int i = 0; i < rank(); ++i) {
                int d = normalize_dim(_order[i], rank());
                EML_DL_CHECK(!used[d], "permute: repeated dimension %d", d);
                used[d] = true;
                t.m_layout.dims[i]    = m_layout.dims[d];
                t.m_layout.strides[i] = m_layout.strides[d];
            }//-
            return t;
        }//()

        tensor permute(std::initializer_list<int> _order) const
        {
            return permute(_order.begin(), int(_order.size()));
        }//()


        /// elements [start, start + length) of a dimension
        tensor narrow(int _dim, int64_t _start, int64_t _length) const
        {
            int d = normalize_dim(_dim, rank());
            EML_DL_CHECK(_start >= 0 && _length >= 0 && _start + _length <= m_layout.dims[d],
                         "narrow: [%lld, %lld) out of the dimension %d of size %lld",
                         (long long)_start, (long long)(_start + _length), d, (long long)m_layout.dims[d]);

            tensor t = *this;
            t.m_layout.offset += _start * m_layout.strides[d];
            t.m_layout.dims[d] = _length;
            return t;
        }//()

        /// element _index of the dimension _dim, the dimension is removed
        tensor select(int _dim, int64_t _index) const
        {
            return narrow(_dim, _index, 1).squeeze(_dim);
        }//()


        tensor unsqueeze(int _dim) const
        {
            EML_DL_CHECK(rank() < max_rank, "unsqueeze: the rank is already %d", max_rank);
            int d = normalize_dim(_dim, rank() + 1);

            tensor t = *this;
            layout &l = t.m_layout;
            for (int i = l.rank; i > d; --i) {
                l.dims[i]    = l.dims[i - 1];
                l.strides[i] = l.strides[i - 1];
            }//-
            l.dims[d]    = 1;
            l.strides[d] = (d < l.rank) ? l.dims[d + 1] * l.strides[d + 1] : 1;
            ++l.rank;
            return t;
        }//()

        tensor squeeze(int _dim) const
        {
            int d = normalize_dim(_dim, rank());
            EML_DL_CHECK(m_layout.dims[d] == 1, "squeeze: the dimension %d is %lld, not 1", d, (long long)m_layout.dims[d]);

            tensor t = *this;
            layout &l = t.m_layout;
            for (int i = d; i < l.rank - 1; ++i) {
                l.dims[i]    = l.dims[i + 1];
                l.strides[i] = l.strides[i + 1];
            }//-
            --l.rank;
            l.dims[l.rank] = 0;
            l.strides[l.rank] = 0;
            return t;
        }//()


        /// view with the shape _shape: the dimensions of size 1 are repeated (stride 0), no copy.
        /// do not write in it: more elements use the same memory
        tensor expand(const shape_t &_shape) const
        {
            EML_DL_CHECK(_shape.size() >= size_t(rank()), "expand: %s -> %s", EML_SHAPE(shape()), EML_SHAPE(_shape));

            tensor t = *this;
            layout l;
            l.rank   = int32_t(_shape.size());
            l.offset = m_layout.offset;
            int shift = l.rank - rank();
            for (int i = 0; i < l.rank; ++i) {
                int src = i - shift;
                int64_t dim    = src >= 0 ? m_layout.dims[src]    : 1;
                int64_t stride = src >= 0 ? m_layout.strides[src] : 0;
                if (dim == _shape[size_t(i)]) {
                    l.dims[i] = dim;
                    l.strides[i] = stride;
                } else if (dim == 1) {
                    l.dims[i] = _shape[size_t(i)];
                    l.strides[i] = 0;
                } else {
                    EML_DL_FAIL("expand: %s -> %s", EML_SHAPE(shape()), EML_SHAPE(_shape));
                }
            }//-
            t.m_layout = l;
            return t;
        }//()


    private:
        const storage* check() const
        {
            EML_DL_CHECK(m_storage, "empty tensor");
            return m_storage.get();
        }//()

        ref_ptr<storage> m_storage;
        layout           m_layout;
    };//[]




//======================================================================================================================
//----PRINT
//======================================================================================================================

    /// "tensor(2, 3) [1 2 3 4 5 6]", at most 16 values
    template<typename T> string_t to_string(const tensor<T> &_t)
    {
        string_t s{"tensor"};
        s.append_frw(_t.shape().str().c_str());
        s.append_frw(" [");
        array_t<T> v = _t.to_host();
        for (size_t i = 0; i < v.size(); ++i) {
            if (i == 16) { s.append_frw(" ..."); break; }
            char buf[64];
            if constexpr (std::is_floating_point_v<T>)
                std::snprintf(buf, sizeof(buf), i ? " %g" : "%g", double(v[i]));
            else
                std::snprintf(buf, sizeof(buf), i ? " %lld" : "%lld", (long long)v[i]);
            s.append_frw(buf);
        }//-
        s.append_frw("]");
        return s;
    }//()



}//{}

#endif //EDERA_MATH_DL_TENSOR_H
