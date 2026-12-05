//
// n-dimensional tensor on a SYCL device (AdaptiveCpp)
//
//  - the copy of a tensor shares the memory (like PyTorch): clone() makes a real copy
//  - reshape (when contiguous), transpose, permute, narrow, unsqueeze, squeeze are views: no copy
//  - the operations are asynchronous on the in-order queue of the context:
//    to_host() and item() wait for the result
//

#ifndef EDERA_MATH_TENSOR_H
#define EDERA_MATH_TENSOR_H

#include "eml/geom/rn/dl_context.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>



namespace eml::dl{



//======================================================================================================================
//----LAYOUT  (it goes into the kernels: trivially copyable, fixed max rank)
//======================================================================================================================

    constexpr int max_rank = 8;

    using shape_t = std::vector<int64_t>;


    struct layout
    {
        int32_t rank = 0;
        int64_t dims   [max_rank] = {};
        int64_t strides[max_rank] = {};
        int64_t offset = 0;     ///< in elements, from the start of the storage


        static layout contiguous(const shape_t &_shape)
        {
            if (_shape.size() > size_t(max_rank))
                throw std::invalid_argument{"eml::dl: rank greater than " + std::to_string(max_rank)};

            layout l;
            l.rank = int32_t(_shape.size());
            int64_t s = 1;
            for (int d = l.rank - 1; d >= 0; --d) {
                if (_shape[d] < 0)
                    throw std::invalid_argument{"eml::dl: negative dimension"};
                l.dims[d]    = _shape[d];
                l.strides[d] = s;
                s *= _shape[d];
            }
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
            }
            return true;
        }//()


        shape_t shape() const
        {
            return shape_t(dims, dims + rank);
        }//()


        /// position in the storage of the element number _i (in row-major order): usable in the kernels
        int64_t offset_of(int64_t _i) const
        {
            int64_t off = offset;
            for (int d = rank - 1; d >= 0; --d) {
                off += (_i % dims[d]) * strides[d];
                _i  /=  dims[d];
            }
            return off;
        }//()
    };//----


    inline int normalize_dim(int _dim, int _rank)
    {
        int d = _dim < 0 ? _dim + _rank : _dim;
        if (d < 0 || d >= _rank)
            throw std::invalid_argument{"eml::dl: dimension " + std::to_string(_dim) + " out of range"};
        return d;
    }//()


    inline std::string to_string(const shape_t &_shape)
    {
        std::string s = "(";
        for (size_t i = 0; i < _shape.size(); ++i)
            s += (i ? ", " : "") + std::to_string(_shape[i]);
        return s + ")";
    }//()




//======================================================================================================================
//----STORAGE  (a block of the caching allocator)
//======================================================================================================================

    class storage
    {
    public:
        storage(std::shared_ptr<context> _ctx, size_t _bytes)
            :m_ctx{std::move(_ctx)}
            ,m_ptr{m_ctx->allocator().allocate(_bytes)}
            ,m_bytes{_bytes}
        {}//()

        storage(const storage&) = delete;
        storage& operator =(const storage&) = delete;

        ~storage()
        {
            m_ctx->allocator().deallocate(m_ptr);
        }//()

        void*                           data()  const { return m_ptr; }
        size_t                          bytes() const { return m_bytes; }
        const std::shared_ptr<context>& ctx()   const { return m_ctx; }

    private:
        std::shared_ptr<context> m_ctx;
        void*                    m_ptr;
        size_t                   m_bytes;
    };//----




//======================================================================================================================
//----RANDOM  (counter based: the same seed gives the same values on every device)
//======================================================================================================================

    namespace detail{

        inline uint64_t splitmix64(uint64_t _x)
        {
            _x += 0x9E3779B97F4A7C15ull;
            _x = (_x ^ (_x >> 30)) * 0xBF58476D1CE4E5B9ull;
            _x = (_x ^ (_x >> 27)) * 0x94D049BB133111EBull;
            return _x ^ (_x >> 31);
        }//()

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

    }//detail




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

        static tensor empty(const shape_t &_shape, std::shared_ptr<context> _ctx = default_context())
        {
            tensor t;
            t.m_layout  = layout::contiguous(_shape);
            t.m_storage = std::make_shared<storage>(std::move(_ctx), size_t(t.m_layout.numel()) * sizeof(T));
            return t;
        }//()

        static tensor full(const shape_t &_shape, T _value, std::shared_ptr<context> _ctx = default_context())
        {
            tensor t = empty(_shape, std::move(_ctx));
            t.fill(_value);
            return t;
        }//()

        static tensor zeros(const shape_t &_shape, std::shared_ptr<context> _ctx = default_context())
        {
            return full(_shape, T(0), std::move(_ctx));
        }//()

        static tensor ones(const shape_t &_shape, std::shared_ptr<context> _ctx = default_context())
        {
            return full(_shape, T(1), std::move(_ctx));
        }//()

        /// rank 0 tensor
        static tensor scalar(T _value, std::shared_ptr<context> _ctx = default_context())
        {
            return full({}, _value, std::move(_ctx));
        }//()

        /// copies the host values (row-major): waits for the copy
        static tensor from_host(const std::vector<T> &_values, const shape_t &_shape,
                                std::shared_ptr<context> _ctx = default_context())
        {
            tensor t = empty(_shape, std::move(_ctx));
            if (size_t(t.numel()) != _values.size())
                throw std::invalid_argument{"eml::dl::tensor::from_host: " + std::to_string(_values.size()) +
                                            " values for the shape " + to_string(_shape)};
            if (!_values.empty())
                t.queue().memcpy(t.data(), _values.data(), _values.size() * sizeof(T)).wait();
            return t;
        }//()

        /// 0, 1, ..., n-1
        static tensor arange(int64_t _n, std::shared_ptr<context> _ctx = default_context())
        {
            tensor t = empty({_n}, std::move(_ctx));
            T *p = t.data();
            if (_n > 0)
                t.queue().parallel_for(sycl::range<1>(size_t(_n)), [=](sycl::id<1> i){ p[i] = T(i[0]); });
            return t;
        }//()

        /// uniform in [lo, hi)
        static tensor uniform(const shape_t &_shape, T _lo, T _hi, uint64_t _seed,
                              std::shared_ptr<context> _ctx = default_context())
        {
            static_assert(std::is_floating_point_v<T>, "uniform: floating point only");
            tensor t = empty(_shape, std::move(_ctx));
            T *p = t.data();
            if (t.numel() > 0)
                t.queue().parallel_for(sycl::range<1>(size_t(t.numel())), [=](sycl::id<1> i){
                    p[i] = _lo + (_hi - _lo) * detail::uniform01<T>(_seed, i[0]);
                });
            return t;
        }//()

        /// normal distribution (Box-Muller)
        static tensor normal(const shape_t &_shape, T _mean, T _stddev, uint64_t _seed,
                             std::shared_ptr<context> _ctx = default_context())
        {
            static_assert(std::is_floating_point_v<T>, "normal: floating point only");
            tensor t = empty(_shape, std::move(_ctx));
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

        bool    defined()       const { return m_storage != nullptr; }
        int     rank()          const { return m_layout.rank; }
        int64_t numel()         const { return m_layout.numel(); }
        shape_t shape()         const { return m_layout.shape(); }
        bool    is_contiguous() const { return m_layout.is_contiguous(); }

        int64_t size  (int _dim) const { return m_layout.dims   [normalize_dim(_dim, rank())]; }
        int64_t stride(int _dim) const { return m_layout.strides[normalize_dim(_dim, rank())]; }

        const layout& get_layout() const { return m_layout; }

        /// start of the storage: the kernels use it with layout::offset_of
        T* base() const { return static_cast<T*>(check()->data()); }

        /// first element (for contiguous tensors it is the whole data)
        T* data() const { return base() + m_layout.offset; }

        const std::shared_ptr<context>& ctx()   const { return check()->ctx(); }
        sycl::queue&                    queue() const { return check()->ctx()->queue(); }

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
                layout l = m_layout;
                queue().parallel_for(sycl::range<1>(size_t(numel())), [=](sycl::id<1> i){
                    b[l.offset_of(int64_t(i[0]))] = _value;
                });
            }
            return *this;
        }//()


        /// copies the values of _src (same shape, any layout, same context)
        tensor& copy_(const tensor &_src)
        {
            if (_src.shape() != shape())
                throw std::invalid_argument{"eml::dl::tensor::copy_: shape " + to_string(_src.shape()) +
                                            " instead of " + to_string(shape())};
            if (_src.ctx() != ctx())
                throw std::invalid_argument{"eml::dl::tensor::copy_: different contexts, use to()"};
            if (numel() == 0)
                return *this;

            if (is_contiguous() && _src.is_contiguous()) {
                queue().memcpy(data(), _src.data(), size_t(numel()) * sizeof(T));
            } else {
                T *d = base();
                const T *s = _src.base();
                layout dl = m_layout, sl = _src.m_layout;
                queue().parallel_for(sycl::range<1>(size_t(numel())), [=](sycl::id<1> i){
                    d[dl.offset_of(int64_t(i[0]))] = s[sl.offset_of(int64_t(i[0]))];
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
        std::vector<T> to_host() const
        {
            tensor c = contiguous();
            std::vector<T> v(size_t(c.numel()));
            if (!v.empty())
                c.queue().memcpy(v.data(), c.data(), v.size() * sizeof(T)).wait();
            else
                c.queue().wait();
            return v;
        }//()

        /// the value of a tensor with one element: waits
        T item() const
        {
            if (numel() != 1)
                throw std::invalid_argument{"eml::dl::tensor::item: " + std::to_string(numel()) + " elements"};
            T v{};
            queue().memcpy(&v, data(), sizeof(T)).wait();
            return v;
        }//()

        /// copy on another device (through the host)
        tensor to(const std::shared_ptr<context> &_ctx) const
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
                    if (infer >= 0)
                        throw std::invalid_argument{"eml::dl::tensor::reshape: more than one -1"};
                    infer = int(i);
                } else {
                    known *= _shape[i];
                }
            }
            if (infer >= 0 && known != 0)
                _shape[size_t(infer)] = numel() / known;

            layout nl = layout::contiguous(_shape);
            if (nl.numel() != numel())
                throw std::invalid_argument{"eml::dl::tensor::reshape: " + to_string(shape()) +
                                            " cannot become " + to_string(_shape)};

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
            if (rank() < 2)
                throw std::invalid_argument{"eml::dl::tensor::t: rank less than 2"};
            return transpose(-2, -1);
        }//()


        /// _order[i] is the old dimension that goes in position i
        tensor permute(const std::vector<int> &_order) const
        {
            if (int(_order.size()) != rank())
                throw std::invalid_argument{"eml::dl::tensor::permute: wrong number of dimensions"};

            tensor t = *this;
            std::vector<bool> used(size_t(rank()), false);
            for (int i = 0; i < rank(); ++i) {
                int d = normalize_dim(_order[size_t(i)], rank());
                if (used[size_t(d)])
                    throw std::invalid_argument{"eml::dl::tensor::permute: repeated dimension"};
                used[size_t(d)] = true;
                t.m_layout.dims[i]    = m_layout.dims[d];
                t.m_layout.strides[i] = m_layout.strides[d];
            }
            return t;
        }//()


        /// elements [start, start + length) of a dimension
        tensor narrow(int _dim, int64_t _start, int64_t _length) const
        {
            int d = normalize_dim(_dim, rank());
            if (_start < 0 || _length < 0 || _start + _length > m_layout.dims[d])
                throw std::invalid_argument{"eml::dl::tensor::narrow: out of range"};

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
            if (rank() >= max_rank)
                throw std::invalid_argument{"eml::dl::tensor::unsqueeze: max rank"};
            int d = normalize_dim(_dim, rank() + 1);

            tensor t = *this;
            layout &l = t.m_layout;
            for (int i = l.rank; i > d; --i) {
                l.dims[i]    = l.dims[i - 1];
                l.strides[i] = l.strides[i - 1];
            }
            l.dims[d]    = 1;
            l.strides[d] = (d < l.rank) ? l.dims[d + 1] * l.strides[d + 1] : 1;
            ++l.rank;
            return t;
        }//()

        tensor squeeze(int _dim) const
        {
            int d = normalize_dim(_dim, rank());
            if (m_layout.dims[d] != 1)
                throw std::invalid_argument{"eml::dl::tensor::squeeze: the dimension is not 1"};

            tensor t = *this;
            layout &l = t.m_layout;
            for (int i = d; i < l.rank - 1; ++i) {
                l.dims[i]    = l.dims[i + 1];
                l.strides[i] = l.strides[i + 1];
            }
            --l.rank;
            l.dims[l.rank] = 0;
            l.strides[l.rank] = 0;
            return t;
        }//()


        /// view with the shape _shape: the dimensions of size 1 are repeated (stride 0), no copy.
        /// do not write in it: more elements use the same memory
        tensor expand(const shape_t &_shape) const
        {
            if (_shape.size() < size_t(rank()) || _shape.size() > size_t(max_rank))
                throw std::invalid_argument{"eml::dl::tensor::expand: " + to_string(shape()) + " -> " + to_string(_shape)};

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
                    throw std::invalid_argument{"eml::dl::tensor::expand: " + to_string(shape()) + " -> " + to_string(_shape)};
                }
            }
            t.m_layout = l;
            return t;
        }//()


    private:
        const storage* check() const
        {
            if (!m_storage)
                throw std::logic_error{"eml::dl::tensor: empty tensor"};
            return m_storage.get();
        }//()

        std::shared_ptr<storage> m_storage;
        layout                   m_layout;
    };//----




//======================================================================================================================
//----PRINT
//======================================================================================================================

    template<typename T> std::string to_string(const tensor<T> &_t)
    {
        std::ostringstream os;
        os << "tensor" << to_string(_t.shape()) << " [";
        std::vector<T> v = _t.to_host();
        for (size_t i = 0; i < v.size(); ++i) {
            if (i == 16) { os << " ..."; break; }
            os << (i ? " " : "") << v[i];
        }
        os << "]";
        return os.str();
    }//()



}//eml::dl

#endif //EDERA_MATH_TENSOR_H
