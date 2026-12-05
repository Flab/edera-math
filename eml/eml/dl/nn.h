//
// Created by Fabio Gagliardi on 12/4/2026.
//
// neural network layers: modules with parameters (vars that want a gradient) and buffers (state without gradient)
//
//  - every module has a forward(); the parameters have names ("0.weight", "2.bias") for save() and load()
//  - train() / eval(): dropout and batch norm behave differently while training
//  - the weights are created with a seed: the same seed gives the same network on every device
//

#ifndef EDERA_MATH_DL_NN_H
#define EDERA_MATH_DL_NN_H

#include "eml/dl/autograd.h"

#include <cmath>
#include <initializer_list>
#include <utility>



namespace eml::dl{



//======================================================================================================================
//----SEEDS
//======================================================================================================================

    namespace detail{
        inline uint64_t& seed_counter()
        {
            static uint64_t counter = 0x5EED0000ull;
            return counter;
        }//()
    }//detail

    /// the layers created without a seed take the next number from here: after manual_seed(s)
    /// the same code creates the same weights
    inline void manual_seed(uint64_t _seed) { detail::seed_counter() = _seed; }

    inline uint64_t next_seed() { return detail::splitmix64(detail::seed_counter()++); }




//======================================================================================================================
//----INIT  (new tensors with the classic distributions)
//======================================================================================================================

    namespace init{

        /// uniform in [-1/sqrt(fan_in), 1/sqrt(fan_in)]: the default of PyTorch for Linear and Conv2d
        template<typename T> tensor<T> lecun_uniform(const shape_t &_shape, int64_t _fan_in, uint64_t _seed,
                                                     const context_ptr &_ctx = default_context())
        {
            T b = T(1) / T(std::sqrt(double(max_of<int64_t>(_fan_in, 1))));
            return tensor<T>::uniform(_shape, -b, b, _seed, _ctx);
        }//()

        /// Glorot: uniform in [-a, a], a = gain * sqrt(6 / (fan_in + fan_out)) (tanh, sigmoid)
        template<typename T> tensor<T> xavier_uniform(const shape_t &_shape, int64_t _fan_in, int64_t _fan_out,
                                                      uint64_t _seed, const context_ptr &_ctx = default_context(),
                                                      double _gain = 1.0)
        {
            T a = T(_gain * std::sqrt(6.0 / double(max_of<int64_t>(_fan_in + _fan_out, 1))));
            return tensor<T>::uniform(_shape, -a, a, _seed, _ctx);
        }//()

        /// He: uniform in [-a, a], a = sqrt(6 / fan_in) (relu)
        template<typename T> tensor<T> kaiming_uniform(const shape_t &_shape, int64_t _fan_in, uint64_t _seed,
                                                       const context_ptr &_ctx = default_context())
        {
            T a = T(std::sqrt(6.0 / double(max_of<int64_t>(_fan_in, 1))));
            return tensor<T>::uniform(_shape, -a, a, _seed, _ctx);
        }//()

        /// He: normal with stddev sqrt(2 / fan_in) (relu)
        template<typename T> tensor<T> kaiming_normal(const shape_t &_shape, int64_t _fan_in, uint64_t _seed,
                                                      const context_ptr &_ctx = default_context())
        {
            T s = T(std::sqrt(2.0 / double(max_of<int64_t>(_fan_in, 1))));
            return tensor<T>::normal(_shape, T(0), s, _seed, _ctx);
        }//()

    }//init




//======================================================================================================================
//----MODULE
//======================================================================================================================

    /// a parameter with its name ("0.weight")
    template<typename T> struct named_param
    {
        string_t name;
        var<T>   value;
    };//----

    /// a buffer (state without gradient) with its name ("1.running_mean")
    template<typename T> struct named_buffer
    {
        string_t  name;
        tensor<T> value;
    };//----


    namespace detail{
        /// prefix + name
        inline string_t join(const string_t &_prefix, const char *_name)
        {
            string_t s{_prefix};
            s.append_frw(_name);
            return s;
        }//()
    }//detail


    template<typename T>
    class module : public ref_counted
    {
    public:
        using param_list  = array_t<named_param<T>>;
        using buffer_list = array_t<named_buffer<T>>;

        virtual ~module() = default;

        virtual var<T> forward(const var<T> &_x) = 0;

        var<T> operator ()(const var<T> &_x) { return forward(_x); }


        /// the parameters of this module and of its children, with their names
        param_list named_parameters() const
        {
            param_list p = make_array<named_param<T>>(16);
            buffer_list b = make_array<named_buffer<T>>(4);
            collect(string_t{}, p, b);
            return p;
        }//()

        /// the state without gradient (for example the running mean of batch norm), with their names
        buffer_list named_buffers() const
        {
            param_list p = make_array<named_param<T>>(16);
            buffer_list b = make_array<named_buffer<T>>(4);
            collect(string_t{}, p, b);
            return b;
        }//()

        array_t<var<T>> parameters() const
        {
            param_list named = named_parameters();
            array_t<var<T>> v = make_array<var<T>>(named.size());
            for (auto &[name, p] : named)
                v.push(p);
            return v;
        }//()

        /// number of values in the parameters
        int64_t parameter_count() const
        {
            int64_t n = 0;
            for (auto &[name, p] : named_parameters())
                n += p.numel();
            return n;
        }//()

        void zero_grad()
        {
            array_t<var<T>> ps = parameters();
            for (var<T> &p : ps)
                p.zero_grad();
        }//()


        virtual void train(bool _on = true) { m_training = _on; }
        void eval() { train(false); }
        bool is_training() const { return m_training; }


        /// adds the parameters and the buffers with the names prefixed by _prefix
        virtual void collect(const string_t &_prefix, param_list &_params, buffer_list &_buffers) const
        {
            (void)_prefix; (void)_params; (void)_buffers;
        }//()

    protected:
        bool m_training = true;
    };//----


    template<typename T> using module_ptr = ref_ptr<module<T>>;




//======================================================================================================================
//----ACTIVATIONS AND SHAPES  (no parameters)
//======================================================================================================================

    template<typename T> struct ReLU    : module<T> { var<T> forward(const var<T> &_x) override { return relu(_x); } };
    template<typename T> struct Sigmoid : module<T> { var<T> forward(const var<T> &_x) override { return sigmoid(_x); } };
    template<typename T> struct Tanh    : module<T> { var<T> forward(const var<T> &_x) override { return tanh(_x); } };

    template<typename T> struct LeakyReLU : module<T>
    {
        T slope;
        explicit LeakyReLU(T _slope = T(0.01)) :slope{_slope} {}
        var<T> forward(const var<T> &_x) override { return leaky_relu(_x, slope); }
    };//----

    template<typename T> struct Softmax : module<T>
    {
        int dim;
        explicit Softmax(int _dim = -1) :dim{_dim} {}
        var<T> forward(const var<T> &_x) override { return softmax(_x, dim); }
    };//----

    /// (N, ...) -> (N, rest)
    template<typename T> struct Flatten : module<T>
    {
        var<T> forward(const var<T> &_x) override { return flatten(_x, 1); }
    };//----




//======================================================================================================================
//----LINEAR
//======================================================================================================================

    /// y = x W^T + b, W (out, in), b (out); x (..., in) -> (..., out)
    template<typename T>
    class Linear : public module<T>
    {
    public:
        var<T> weight;
        var<T> bias;

        Linear(int64_t _in, int64_t _out, bool _bias = true,
               const context_ptr &_ctx = default_context(), uint64_t _seed = next_seed())
        {
            weight = var<T>{init::lecun_uniform<T>({_out, _in}, _in, _seed, _ctx), true};
            if (_bias)
                bias = var<T>{init::lecun_uniform<T>({_out}, _in, detail::splitmix64(_seed), _ctx), true};
        }//()

        var<T> forward(const var<T> &_x) override
        {
            var<T> y = matmul(_x, transpose(weight, 0, 1));
            return bias.defined() ? y + bias : y;
        }//()

        void collect(const string_t &_prefix, typename module<T>::param_list &_params,
                     typename module<T>::buffer_list&) const override
        {
            _params.push_expand(named_param<T>{detail::join(_prefix, "weight"), weight});
            if (bias.defined())
                _params.push_expand(named_param<T>{detail::join(_prefix, "bias"), bias});
        }//()
    };//----




//======================================================================================================================
//----CONV2D
//======================================================================================================================

    /// NCHW, W (out, in, k, k), b (out)
    template<typename T>
    class Conv2d : public module<T>
    {
    public:
        var<T>  weight;
        var<T>  bias;
        int64_t stride, padding, dilation;

        Conv2d(int64_t _in, int64_t _out, int64_t _kernel, int64_t _stride = 1, int64_t _padding = 0,
               bool _bias = true, const context_ptr &_ctx = default_context(), uint64_t _seed = next_seed(),
               int64_t _dilation = 1)
            :stride{_stride}, padding{_padding}, dilation{_dilation}
        {
            int64_t fan_in = _in * _kernel * _kernel;
            weight = var<T>{init::lecun_uniform<T>({_out, _in, _kernel, _kernel}, fan_in, _seed, _ctx), true};
            if (_bias)
                bias = var<T>{init::lecun_uniform<T>({_out}, fan_in, detail::splitmix64(_seed), _ctx), true};
        }//()

        var<T> forward(const var<T> &_x) override
        {
            return conv2d(_x, weight, bias, stride, padding, dilation);
        }//()

        void collect(const string_t &_prefix, typename module<T>::param_list &_params,
                     typename module<T>::buffer_list&) const override
        {
            _params.push_expand(named_param<T>{detail::join(_prefix, "weight"), weight});
            if (bias.defined())
                _params.push_expand(named_param<T>{detail::join(_prefix, "bias"), bias});
        }//()
    };//----




//======================================================================================================================
//----POOLING
//======================================================================================================================

    template<typename T> struct MaxPool2d : module<T>
    {
        int64_t kernel, stride, padding;
        explicit MaxPool2d(int64_t _kernel, int64_t _stride = 0, int64_t _padding = 0)
            :kernel{_kernel}, stride{_stride}, padding{_padding} {}
        var<T> forward(const var<T> &_x) override { return max_pool2d(_x, kernel, stride, padding); }
    };//----

    /// (N, C, H, W) -> (N, C)
    template<typename T> struct GlobalAvgPool2d : module<T>
    {
        var<T> forward(const var<T> &_x) override { return global_avg_pool2d(_x); }
    };//----




//======================================================================================================================
//----DROPOUT
//======================================================================================================================

    /// only while training; every forward uses a new mask
    template<typename T>
    class Dropout : public module<T>
    {
    public:
        T p;

        explicit Dropout(T _p = T(0.5), uint64_t _seed = next_seed()) :p{_p}, m_seed{_seed} {}

        var<T> forward(const var<T> &_x) override
        {
            return dropout(_x, p, detail::splitmix64(m_seed + m_step++), this->m_training);
        }//()

    private:
        uint64_t m_seed;
        uint64_t m_step = 0;
    };//----




//======================================================================================================================
//----BATCH NORM
//======================================================================================================================

    /// normalizes every feature (N, C) or channel (N, C, H, W) with the mean and the variance of the batch;
    /// in eval() it uses the running mean and variance collected while training
    template<typename T>
    class BatchNorm : public module<T>
    {
    public:
        var<T>    weight;           ///< gamma (C)
        var<T>    bias;             ///< beta (C)
        tensor<T> running_mean;
        tensor<T> running_var;
        T         momentum;
        T         eps;

        explicit BatchNorm(int64_t _features, T _momentum = T(0.1), T _eps = T(1e-5),
                           const context_ptr &_ctx = default_context())
            :momentum{_momentum}, eps{_eps}
        {
            weight       = var<T>{tensor<T>::ones ({_features}, _ctx), true};
            bias         = var<T>{tensor<T>::zeros({_features}, _ctx), true};
            running_mean = tensor<T>::zeros({_features}, _ctx);
            running_var  = tensor<T>::ones ({_features}, _ctx);
        }//()


        var<T> forward(const var<T> &_x) override
        {
            EML_DL_CHECK(_x.rank() == 2 || _x.rank() == 4, "BatchNorm: input %s, (N, C) or (N, C, H, W) expected",
                         EML_SHAPE(_x.shape()));
            const int64_t c = _x.size(1);
            const shape_t bshape = _x.rank() == 2 ? shape_t{1, c} : shape_t{1, c, 1, 1};
            static constexpr int dims2[] = {0};
            static constexpr int dims4[] = {0, 2, 3};
            const int *dims = _x.rank() == 2 ? dims2 : dims4;
            const int ndims = _x.rank() == 2 ? 1 : 3;

            var<T> xhat;
            if (this->m_training) {
                var<T> mu  = mean(_x, dims, ndims, true);
                var<T> xc  = _x - mu;
                var<T> var_ = mean(xc * xc, dims, ndims, true);
                xhat = xc / sqrt(var_ + eps);

                // running statistics: unbiased variance, like PyTorch
                no_grad_guard ng;
                T n = T(_x.numel() / c);
                T unbias = n > T(1) ? n / (n - T(1)) : T(1);
                running_mean.copy_(running_mean * (T(1) - momentum) + mu.value().reshape({c}) * momentum);
                running_var .copy_(running_var  * (T(1) - momentum) + var_.value().reshape({c}) * (momentum * unbias));
            } else {
                var<T> mu {running_mean.reshape(bshape)};
                var<T> inv{map(running_var, [e = eps](T v){ return T(1) / sycl::sqrt(v + e); }).reshape(bshape)};
                xhat = (_x - mu) * inv;
            }
            return xhat * reshape(weight, bshape) + reshape(bias, bshape);
        }//()


        void collect(const string_t &_prefix, typename module<T>::param_list &_params,
                     typename module<T>::buffer_list &_buffers) const override
        {
            _params.push_expand(named_param<T>{detail::join(_prefix, "weight"), weight});
            _params.push_expand(named_param<T>{detail::join(_prefix, "bias"), bias});
            _buffers.push_expand(named_buffer<T>{detail::join(_prefix, "running_mean"), running_mean});
            _buffers.push_expand(named_buffer<T>{detail::join(_prefix, "running_var"), running_var});
        }//()
    };//----




//======================================================================================================================
//----SEQUENTIAL
//======================================================================================================================

    /// the modules one after the other; the names of the parameters start with the index ("0.weight")
    template<typename T>
    class Sequential : public module<T>
    {
    public:
        Sequential() = default;

        Sequential(std::initializer_list<module_ptr<T>> _modules)
        {
            m_modules.reserve(max_of<size_t>(_modules.size(), 1));
            for (const module_ptr<T> &m : _modules)
                m_modules.push(m);
        }//()

        Sequential& add(module_ptr<T> _m)
        {
            m_modules.push_expand(std::move(_m));
            return *this;
        }//()

        /// creates the module in place: seq.emplace<Linear<float>>(2, 16)
        template<typename M, typename... Args> M& emplace(Args&&... _args)
        {
            ref_ptr<M> m = make_ref<M>(std::forward<Args>(_args)...);
            M &ref = *m;
            m_modules.push_expand(module_ptr<T>{std::move(m)});
            return ref;
        }//()

        size_t size() const { return m_modules.size(); }
        const module_ptr<T>& operator [](size_t _i) const { return m_modules[_i]; }

        var<T> forward(const var<T> &_x) override
        {
            var<T> x = _x;
            for (auto &m : m_modules)
                x = m->forward(x);
            return x;
        }//()

        void train(bool _on = true) override
        {
            this->m_training = _on;
            for (auto &m : m_modules)
                m->train(_on);
        }//()

        void collect(const string_t &_prefix, typename module<T>::param_list &_params,
                     typename module<T>::buffer_list &_buffers) const override
        {
            for (size_t i = 0; i < m_modules.size(); ++i)
            {
                char idx[32];
                std::snprintf(idx, sizeof(idx), "%zu.", i);
                m_modules[i]->collect(detail::join(_prefix, idx), _params, _buffers);
            }
        }//()

    private:
        array_t<module_ptr<T>> m_modules;
    };//----



}//eml::dl

#endif //EDERA_MATH_DL_NN_H
