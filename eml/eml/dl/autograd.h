//
// Created by Fabio Gagliardi on 12/4/2026.
//
// reverse mode automatic differentiation on the tensors
//
//  - var<T> is a tensor that remembers the operation that made it (like a PyTorch tensor with requires_grad)
//  - every operation on vars with requires_grad builds a node of the graph; backward() walks the graph
//    from the end and gives to every leaf var its gradient (grad())
//  - the gradients of the leaves are ADDED at every backward(): zero_grad() (or the optimizer) clears them
//  - after backward() the graph is released: call backward() once for every forward
//  - no_grad_guard turns the graph off (evaluation, optimizer steps)
//  - the gradients are tensors computed with the operations of tensor_ops.h: they run on the GPU too
//

#ifndef EDERA_MATH_DL_AUTOGRAD_H
#define EDERA_MATH_DL_AUTOGRAD_H

#include "eml/dl/conv_ops.h"
#include "eml/dl/tensor_ops.h"

#include <atomic>
#include <initializer_list>
#include <utility>



namespace eml::dl{



//======================================================================================================================
//----GRAD MODE
//======================================================================================================================

    namespace detail{
        inline bool& grad_mode()
        {
            thread_local bool on = true;
            return on;
        }//()
    }//detail

    /// false inside a no_grad_guard: the operations do not build the graph
    inline bool is_grad_enabled() { return detail::grad_mode(); }


    /// turns the graph off until the end of the scope (in this thread)
    class no_grad_guard
    {
    public:
        no_grad_guard() :m_prev{detail::grad_mode()} { detail::grad_mode() = false; }
        ~no_grad_guard() { detail::grad_mode() = m_prev; }

        no_grad_guard(const no_grad_guard&) = delete;
        no_grad_guard& operator =(const no_grad_guard&) = delete;

    private:
        bool m_prev;
    };//----




//======================================================================================================================
//----NODE
//======================================================================================================================

    /// one value of the graph; the vars share it
    template<typename T>
    struct grad_node : ref_counted
    {
        using grads_t       = array_t<tensor<T>>;
        /// from the gradient of the output to the gradients of the parents;
        /// need[i] is false when the parent i does not want a gradient (it can stay undefined)
        using backward_fn_t = unique_fn<grads_t(const tensor<T> &_grad, const bool *_need)>;

        tensor<T>                       value;
        tensor<T>                       grad;
        bool                            requires_grad = false;
        array_t<ref_ptr<grad_node>>     parents;
        backward_fn_t                   backward;
        const char*                     op    = "leaf";
        uint64_t                        visit = 0;          ///< mark of the last backward() that reached it

        bool is_leaf() const { return !backward; }
    };//----


    namespace detail{

        /// a new mark for every backward(): a node with this mark was already visited
        inline uint64_t next_visit()
        {
            static std::atomic<uint64_t> counter{0};
            return ++counter;
        }//()

        /// the gradients returned by a backward function
        template<typename T, typename... G> array_t<tensor<T>> grads(G&&... _g)
        {
            array_t<tensor<T>> a = make_array<tensor<T>>(sizeof...(G));
            (a.push(std::forward<G>(_g)), ...);
            return a;
        }//()

    }//detail




//======================================================================================================================
//----VAR
//======================================================================================================================

    template<typename T>
    class var
    {
    public:
        using value_type = T;
        using node_t     = grad_node<T>;

        var() = default;

        /// a leaf: with _requires_grad it gets a gradient from backward()
        explicit var(tensor<T> _value, bool _requires_grad = false)
            :m_node{make_ref<node_t>()}
        {
            m_node->value = std::move(_value);
            m_node->requires_grad = _requires_grad;
        }//()


    //----INFO

        bool    defined()       const { return m_node && m_node->value.defined(); }
        bool    requires_grad() const { return check()->requires_grad; }
        bool    is_leaf()       const { return check()->is_leaf(); }
        const char* op()        const { return check()->op; }

        shape_t shape()          const { return value().shape(); }
        int     rank()           const { return value().rank(); }
        int64_t numel()          const { return value().numel(); }
        int64_t size(int _dim)   const { return value().size(_dim); }

        const context_ptr& ctx() const { return value().ctx(); }


    //----VALUE AND GRADIENT

        /// the tensor: it shares the memory, writing in it changes the var (the optimizers do it)
        const tensor<T>& value() const { return check()->value; }
        tensor<T>&       value()       { return check()->value; }

        /// undefined until a backward() reaches this leaf
        const tensor<T>& grad() const { return check()->grad; }

        void zero_grad() { check()->grad = tensor<T>{}; }

        /// only for leaves
        var& requires_grad_(bool _on = true)
        {
            EML_DL_CHECK(is_leaf(), "var::requires_grad_: only the leaves");
            m_node->requires_grad = _on;
            return *this;
        }//()

        /// the same value, without the graph
        var detach() const { return var{value(), false}; }

        T item() const { return value().item(); }


    //----BACKWARD

        /// for a var with one element (the loss): the gradient starts from 1
        void backward() const
        {
            EML_DL_CHECK(numel() == 1, "var::backward: the var has %lld elements, give the gradient of the output",
                         (long long)numel());
            backward(tensor<T>::ones(shape(), ctx()));
        }//()

        /// _grad: the gradient of the final value with respect to this var (same shape)
        void backward(const tensor<T> &_grad) const;


        node_t*                        node()     const { return m_node.get(); }
        const ref_ptr<node_t>&         node_ptr() const { return m_node; }

    private:
        node_t* check() const
        {
            EML_DL_CHECK(m_node, "empty var");
            return m_node.get();
        }//()

        ref_ptr<node_t> m_node;
    };//----




//======================================================================================================================
//----GRAPH
//======================================================================================================================

    namespace detail{

        /// the result of an operation: a node with the parents and the backward function, if a parent needs it
        template<typename T, typename F>
        var<T> make_op(tensor<T> _value, std::initializer_list<const var<T>*> _inputs, const char *_op, F &&_backward)
        {
            var<T> out{std::move(_value), false};
            if (!is_grad_enabled())
                return out;

            bool need = false;
            for (const var<T> *in : _inputs)
                need = need || in->requires_grad();
            if (!need)
                return out;

            grad_node<T> *n = out.node();
            n->requires_grad = true;
            n->op = _op;
            n->parents.reserve(_inputs.size());
            for (const var<T> *in : _inputs)
                n->parents.push(in->node_ptr());
            n->backward = std::forward<F>(_backward);
            return out;
        }//()


        /// same as make_op, for a list of inputs
        template<typename T, typename F>
        var<T> make_op_n(tensor<T> _value, const array_t<var<T>> &_inputs, const char *_op, F &&_backward)
        {
            var<T> out{std::move(_value), false};
            if (!is_grad_enabled())
                return out;

            bool need = false;
            for (const var<T> &in : _inputs)
                need = need || in.requires_grad();
            if (!need)
                return out;

            grad_node<T> *n = out.node();
            n->requires_grad = true;
            n->op = _op;
            n->parents.reserve(max_of<size_t>(_inputs.size(), 1));
            for (const var<T> &in : _inputs)
                n->parents.push(in.node_ptr());
            n->backward = std::forward<F>(_backward);
            return out;
        }//()


        /// adds a gradient; never in place: the gradients can share memory with other tensors
        template<typename T> void accumulate(grad_node<T> &_n, const tensor<T> &_g)
        {
            EML_DL_CHECK(_g.shape() == _n.value.shape(), "backward: gradient %s for a value %s (op %s)",
                         EML_SHAPE(_g.shape()), EML_SHAPE(_n.value.shape()), _n.op);
            if (!_n.grad.defined()) {
                // a leaf keeps a contiguous gradient (the optimizers read it as a flat array). an intermediate
                // node keeps a strided view as it is (a transposed gradient goes back contiguous through the
                // transpose backward); only an expanded view (stride 0) becomes real memory
                bool expanded = false;
                for (int64_t d = 0; d < _g.rank(); ++d)
                    expanded |= _g.stride(d) == 0 && _g.size(d) > 1;
                _n.grad = _g.is_contiguous() || (!_n.is_leaf() && !expanded) ? _g : _g.contiguous();
            }
            else
                _n.grad = _n.grad + _g;
        }//()

    }//detail


    template<typename T>
    void var<T>::backward(const tensor<T> &_grad) const
    {
        node_t *root = check();
        EML_DL_CHECK(root->requires_grad, "var::backward: the var does not require the gradient");
        EML_DL_CHECK(_grad.shape() == shape(), "var::backward: gradient %s for a var %s",
                     EML_SHAPE(_grad.shape()), EML_SHAPE(shape()));

        // topological order (iterative depth first search: the graphs can be deep).
        // order keeps the nodes alive: releasing the graph below would destroy them
        struct frame { ref_ptr<node_t> node; size_t next; };
        const uint64_t mark = detail::next_visit();
        array_t<ref_ptr<node_t>> order = make_array<ref_ptr<node_t>>(64);
        array_t<frame> stack = make_array<frame>(64);
        stack.push_expand(frame{m_node, 0});
        root->visit = mark;
        while (!stack.empty()) {
            frame &f = stack[stack.size() - 1];
            node_t *n = f.node.get();
            if (f.next < n->parents.size()) {
                ref_ptr<node_t> p = n->parents[f.next++];
                if (p->requires_grad && p->visit != mark) {
                    p->visit = mark;
                    stack.push_expand(frame{std::move(p), 0});      // f is not used after this
                }
            } else {
                order.push_expand(std::move(f.node));
                stack.pop();
            }
        }

        // order has the parents before the children: from the end to the start
        detail::accumulate(*root, _grad);
        bool need[256];
        for (size_t k = order.size(); k-- > 0;) {
            node_t *n = order[k].get();
            if (n->is_leaf())
                continue;

            tensor<T> g = std::move(n->grad);
            n->grad = tensor<T>{};
            if (g.defined()) {
                const size_t np = n->parents.size();
                array_t<bool> big;                                    // only for cat with many inputs
                bool *nd = need;
                if (np > sizeof(need)) {
                    big = filled_array<bool>(np);
                    nd = big.data();
                }
                for (size_t i = 0; i < np; ++i)
                    nd[i] = n->parents[i]->requires_grad;

                array_t<tensor<T>> grads = n->backward(g, nd);
                for (size_t i = 0; i < np && i < grads.size(); ++i)
                    if (nd[i] && grads[i].defined())
                        detail::accumulate(*n->parents[i], grads[i]);
            }

            // the graph is used once: its memory is released now
            n->backward = nullptr;
            n->parents.clear();
            n->requires_grad = false;
        }
    }//()




//======================================================================================================================
//----ARITHMETIC  (with broadcasting)
//======================================================================================================================

    template<typename T> var<T> operator +(const var<T> &_a, const var<T> &_b)
    {
        shape_t sa = _a.shape(), sb = _b.shape();
        return detail::make_op(_a.value() + _b.value(), {&_a, &_b}, "add",
            [=](const tensor<T> &g, const bool *need){
                return detail::grads<T>(need[0] ? sum_to(g, sa) : tensor<T>{},
                                              need[1] ? sum_to(g, sb) : tensor<T>{});
            });
    }//()

    template<typename T> var<T> operator -(const var<T> &_a, const var<T> &_b)
    {
        shape_t sa = _a.shape(), sb = _b.shape();
        return detail::make_op(_a.value() - _b.value(), {&_a, &_b}, "sub",
            [=](const tensor<T> &g, const bool *need){
                return detail::grads<T>(need[0] ? sum_to(g, sa) : tensor<T>{},
                                              need[1] ? sum_to(-g, sb) : tensor<T>{});
            });
    }//()

    template<typename T> var<T> operator *(const var<T> &_a, const var<T> &_b)
    {
        tensor<T> a = _a.value(), b = _b.value();
        return detail::make_op(a * b, {&_a, &_b}, "mul",
            [=](const tensor<T> &g, const bool *need){
                return detail::grads<T>(need[0] ? sum_to(g * b, a.shape()) : tensor<T>{},
                                              need[1] ? sum_to(g * a, b.shape()) : tensor<T>{});
            });
    }//()

    template<typename T> var<T> operator /(const var<T> &_a, const var<T> &_b)
    {
        tensor<T> a = _a.value(), b = _b.value();
        return detail::make_op(a / b, {&_a, &_b}, "div",
            [=](const tensor<T> &g, const bool *need){
                tensor<T> ga, gb;
                if (need[0])
                    ga = sum_to(g / b, a.shape());
                if (need[1])
                    gb = sum_to(zip(g * a, b, [](T x, T y){ return -x / (y * y); }), b.shape());
                return detail::grads<T>(ga, gb);
            });
    }//()


    template<typename T> var<T> operator -(const var<T> &_a)
    {
        return detail::make_op(-_a.value(), {&_a}, "neg",
            [](const tensor<T> &g, const bool*){ return detail::grads<T>(-g); });
    }//()

    template<typename T> var<T> operator +(const var<T> &_a, T _s)
    {
        return detail::make_op(_a.value() + _s, {&_a}, "add_scalar",
            [](const tensor<T> &g, const bool*){ return detail::grads<T>(g); });
    }//()

    template<typename T> var<T> operator -(const var<T> &_a, T _s) { return _a + (-_s); }
    template<typename T> var<T> operator +(T _s, const var<T> &_a) { return _a + _s; }

    template<typename T> var<T> operator -(T _s, const var<T> &_a)
    {
        return detail::make_op(_s - _a.value(), {&_a}, "rsub_scalar",
            [](const tensor<T> &g, const bool*){ return detail::grads<T>(-g); });
    }//()

    template<typename T> var<T> operator *(const var<T> &_a, T _s)
    {
        return detail::make_op(_a.value() * _s, {&_a}, "mul_scalar",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(g * _s); });
    }//()

    template<typename T> var<T> operator *(T _s, const var<T> &_a) { return _a * _s; }
    template<typename T> var<T> operator /(const var<T> &_a, T _s) { return _a * (T(1) / _s); }

    template<typename T> var<T> operator /(T _s, const var<T> &_a)
    {
        tensor<T> a = _a.value();
        return detail::make_op(_s / a, {&_a}, "rdiv_scalar",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>(zip(g, a, [=](T gv, T x){ return -gv * _s / (x * x); }));
            });
    }//()




//======================================================================================================================
//----ELEMENT BY ELEMENT FUNCTIONS
//======================================================================================================================

    template<typename T> var<T> exp(const var<T> &_a)
    {
        tensor<T> y = exp(_a.value());
        return detail::make_op(y, {&_a}, "exp",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(g * y); });
    }//()

    template<typename T> var<T> log(const var<T> &_a)
    {
        tensor<T> x = _a.value();
        return detail::make_op(log(x), {&_a}, "log",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(g / x); });
    }//()

    template<typename T> var<T> sqrt(const var<T> &_a)
    {
        tensor<T> y = sqrt(_a.value());
        return detail::make_op(y, {&_a}, "sqrt",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>(zip(g, y, [](T gv, T yv){ return gv * T(0.5) / yv; }));
            });
    }//()

    template<typename T> var<T> pow(const var<T> &_a, T _e)
    {
        tensor<T> x = _a.value();
        return detail::make_op(pow(x, _e), {&_a}, "pow",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>(zip(g, x, [=](T gv, T xv){ return gv * _e * sycl::pow(xv, _e - T(1)); }));
            });
    }//()

    template<typename T> var<T> square(const var<T> &_a) { return _a * _a; }

    template<typename T> var<T> abs(const var<T> &_a)
    {
        tensor<T> x = _a.value();
        return detail::make_op(abs(x), {&_a}, "abs",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>(zip(g, x, [](T gv, T xv){
                    return xv > T(0) ? gv : (xv < T(0) ? -gv : T(0));
                }));
            });
    }//()

    template<typename T> var<T> tanh(const var<T> &_a)
    {
        tensor<T> y = tanh(_a.value());
        return detail::make_op(y, {&_a}, "tanh",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>(zip(g, y, [](T gv, T yv){ return gv * (T(1) - yv * yv); }));
            });
    }//()

    template<typename T> var<T> sigmoid(const var<T> &_a)
    {
        tensor<T> y = sigmoid(_a.value());
        return detail::make_op(y, {&_a}, "sigmoid",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>(zip(g, y, [](T gv, T yv){ return gv * yv * (T(1) - yv); }));
            });
    }//()

    template<typename T> var<T> relu(const var<T> &_a)
    {
        tensor<T> x = _a.value();
        return detail::make_op(relu(x), {&_a}, "relu",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>(zip(g, x, [](T gv, T xv){ return xv > T(0) ? gv : T(0); }));
            });
    }//()

    template<typename T> var<T> leaky_relu(const var<T> &_a, T _slope = T(0.01))
    {
        tensor<T> x = _a.value();
        return detail::make_op(map(x, [=](T v){ return v > T(0) ? v : _slope * v; }), {&_a}, "leaky_relu",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>(zip(g, x, [=](T gv, T xv){ return xv > T(0) ? gv : _slope * gv; }));
            });
    }//()




//======================================================================================================================
//----REDUCTIONS
//======================================================================================================================

    template<typename T> var<T> sum(const var<T> &_a)
    {
        shape_t s = _a.shape();
        return detail::make_op(sum(_a.value()), {&_a}, "sum",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(g.expand(s)); });
    }//()

    template<typename T> var<T> mean(const var<T> &_a)
    {
        shape_t s = _a.shape();
        T n = T(_a.numel());
        return detail::make_op(mean(_a.value()), {&_a}, "mean",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>((g / n).expand(s)); });
    }//()

    template<typename T> var<T> sum(const var<T> &_a, int _dim, bool _keepdim = false)
    {
        shape_t s = _a.shape();
        int d = normalize_dim(_dim, _a.rank());
        return detail::make_op(sum(_a.value(), d, _keepdim), {&_a}, "sum_dim",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>((_keepdim ? g : g.unsqueeze(d)).expand(s));
            });
    }//()

    template<typename T> var<T> mean(const var<T> &_a, int _dim, bool _keepdim = false)
    {
        shape_t s = _a.shape();
        int d = normalize_dim(_dim, _a.rank());
        T n = T(s[size_t(d)]);
        return detail::make_op(mean(_a.value(), d, _keepdim), {&_a}, "mean_dim",
            [=](const tensor<T> &g, const bool*){
                return detail::grads<T>(((_keepdim ? g : g.unsqueeze(d)) / n).expand(s));
            });
    }//()

    /// mean over several dimensions (kept with size 1 if _keepdim)
    template<typename T> var<T> mean(const var<T> &_a, const int *_dims, int _n, bool _keepdim)
    {
        EML_DL_CHECK(_n >= 0 && _n <= max_rank, "mean: %d dimensions", _n);
        int dims[max_rank];
        for (int i = 0; i < _n; ++i)
            dims[i] = normalize_dim(_dims[i], _a.rank());
        small_sort(dims, size_t(_n));
        var<T> r = _a;
        for (int i = 0; i < _n; ++i)
            r = mean(r, dims[i], true);
        if (!_keepdim)
            for (int i = _n; i-- > 0;)
                r = squeeze(r, dims[i]);
        return r;
    }//()

    template<typename T> var<T> mean(const var<T> &_a, std::initializer_list<int> _dims, bool _keepdim)
    {
        return mean(_a, _dims.begin(), int(_dims.size()), _keepdim);
    }//()

    /// the gradient goes to ONE max: the first one along the dimension, the same that argmax gives
    /// (with repeated values max is not differentiable; this is the choice of PyTorch max(dim))
    template<typename T> var<T> max(const var<T> &_a, int _dim, bool _keepdim = false)
    {
        int d = normalize_dim(_dim, _a.rank());
        tensor<T> x = _a.value();
        tensor<T> m = max(x, d, true);
        tensor<int64_t> idx = argmax(x, d, true);
        shape_t s = x.shape();
        return detail::make_op(_keepdim ? m : m.squeeze(d), {&_a}, "max_dim",
            [=](const tensor<T> &g, const bool*){
                // one work-item for each input element: it takes the gradient if it is the chosen max
                tensor<T> cg = (_keepdim ? g : g.unsqueeze(d)).contiguous();
                tensor<T> out = tensor<T>::empty(s, cg.ctx());
                if (out.numel() == 0)
                    return detail::grads<T>(out);
                detail::dim_split sp{s, d};
                const T *gp = cg.data();
                const int64_t *ip = idx.data();
                T *o = out.data();
                cg.queue().parallel_for(sycl::range<1>(size_t(out.numel())), [=](sycl::id<1> i){
                    int64_t k  = int64_t(i[0]);
                    int64_t in = k % sp.inner;
                    int64_t kd = (k / sp.inner) % sp.size;
                    int64_t ou = k / (sp.inner * sp.size);
                    int64_t r  = ou * sp.inner + in;
                    o[i] = ip[r] == kd ? gp[r] : T(0);
                });
                return detail::grads<T>(out);
            });
    }//()




//======================================================================================================================
//----SOFTMAX
//======================================================================================================================

    template<typename T> var<T> softmax(const var<T> &_a, int _dim = -1)
    {
        int d = normalize_dim(_dim, _a.rank());
        tensor<T> y = softmax(_a.value(), d);
        return detail::make_op(y, {&_a}, "softmax",
            [=](const tensor<T> &g, const bool*){
                // y * (g - sum(g * y))
                tensor<T> gy = g * y;
                return detail::grads<T>(gy - y * sum(gy, d, true));
            });
    }//()

    template<typename T> var<T> log_softmax(const var<T> &_a, int _dim = -1)
    {
        int d = normalize_dim(_dim, _a.rank());
        tensor<T> y = log_softmax(_a.value(), d);
        return detail::make_op(y, {&_a}, "log_softmax",
            [=](const tensor<T> &g, const bool*){
                // g - softmax * sum(g)
                return detail::grads<T>(g - exp(y) * sum(g, d, true));
            });
    }//()




//======================================================================================================================
//----MATMUL
//======================================================================================================================

    /// (M,K)@(K,N)  |  (B,M,K)@(B,K,N)  |  (B,M,K)@(K,N)
    ///
    /// the gradient of an input that is a transposed view (as W^T in Linear) is computed transposed too:
    /// for b = W^T the gradient is (g^T a)^T, a view of a contiguous (N, K) tensor. the backward of the
    /// transpose turns it back into a contiguous gradient for W: no copy anywhere
    template<typename T> var<T> matmul(const var<T> &_a, const var<T> &_b)
    {
        tensor<T> a = _a.value(), b = _b.value();
        return detail::make_op(matmul(a, b), {&_a, &_b}, "matmul",
            [=](const tensor<T> &g, const bool *need){
                tensor<T> ga, gb;
                if (need[0]) {
                    if (is_transposed(a) && b.rank() >= a.rank()) // ga^T = b g^T (b 2D with a 3D would be 2D@3D)
                        ga = matmul(b, g.transpose(-2, -1)).transpose(-2, -1);
                    else                                        // ga = g b^T
                        ga = matmul(g, b.transpose(-2, -1));
                }
                if (need[1]) {
                    if (a.rank() == 3 && b.rank() == 2) {      // the same B for every batch: the batches are summed
                        tensor<T> a2 = a.reshape({-1, a.size(-1)});
                        tensor<T> g2 = g.reshape({-1, g.size(-1)});
                        gb = is_transposed(b) ? matmul(g2.t(), a2).t() : matmul(a2.t(), g2);
                    } else if (is_transposed(b)) {             // gb^T = g^T a
                        gb = matmul(g.transpose(-2, -1), a).transpose(-2, -1);
                    } else {                                    // gb = a^T g
                        gb = matmul(a.transpose(-2, -1), g);
                    }
                }
                return detail::grads<T>(ga, gb);
            });
    }//()




//======================================================================================================================
//----VIEWS AND SHAPES
//======================================================================================================================

    template<typename T> var<T> reshape(const var<T> &_a, const shape_t &_shape)
    {
        shape_t s = _a.shape();
        return detail::make_op(_a.value().reshape(_shape), {&_a}, "reshape",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(g.reshape(s)); });
    }//()

    template<typename T> var<T> flatten(const var<T> &_a, int _start_dim = 1)
    {
        int d = normalize_dim(_start_dim, _a.rank());
        shape_t s = _a.shape().prefix(size_t(d));
        s.push_back(-1);
        return reshape(_a, s);
    }//()

    template<typename T> var<T> transpose(const var<T> &_a, int _d0, int _d1)
    {
        return detail::make_op(_a.value().transpose(_d0, _d1), {&_a}, "transpose",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(g.transpose(_d0, _d1)); });
    }//()

    template<typename T> var<T> permute(const var<T> &_a, const int *_order, int _n)
    {
        tensor<T> y = _a.value().permute(_order, _n);          // checks the order
        int inv[max_rank] = {};
        for (int i = 0; i < _n; ++i)
            inv[normalize_dim(_order[i], _a.rank())] = i;
        return detail::make_op(y, {&_a}, "permute",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(g.permute(inv, _n)); });
    }//()

    template<typename T> var<T> permute(const var<T> &_a, std::initializer_list<int> _order)
    {
        return permute(_a, _order.begin(), int(_order.size()));
    }//()

    template<typename T> var<T> unsqueeze(const var<T> &_a, int _dim)
    {
        int d = normalize_dim(_dim, _a.rank() + 1);
        return detail::make_op(_a.value().unsqueeze(d), {&_a}, "unsqueeze",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(g.squeeze(d)); });
    }//()

    template<typename T> var<T> squeeze(const var<T> &_a, int _dim)
    {
        int d = normalize_dim(_dim, _a.rank());
        return detail::make_op(_a.value().squeeze(d), {&_a}, "squeeze",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(g.unsqueeze(d)); });
    }//()

    template<typename T> var<T> expand(const var<T> &_a, const shape_t &_shape)
    {
        shape_t s = _a.shape();
        return detail::make_op(_a.value().expand(_shape), {&_a}, "expand",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(sum_to(g, s)); });
    }//()

    template<typename T> var<T> narrow(const var<T> &_a, int _dim, int64_t _start, int64_t _length)
    {
        shape_t s = _a.shape();
        int d = normalize_dim(_dim, _a.rank());
        return detail::make_op(_a.value().narrow(d, _start, _length), {&_a}, "narrow",
            [=](const tensor<T> &g, const bool*){
                tensor<T> full = tensor<T>::zeros(s, g.ctx());
                full.narrow(d, _start, _length).copy_(g);
                return detail::grads<T>(full);
            });
    }//()

    template<typename T> var<T> select(const var<T> &_a, int _dim, int64_t _index)
    {
        return squeeze(narrow(_a, _dim, _index, 1), _dim);
    }//()


    /// joins the vars along a dimension (the other dimensions must be equal)
    template<typename T> var<T> cat(const array_t<var<T>> &_vars, int _dim)
    {
        EML_DL_CHECK(!_vars.empty(), "cat: no vars");
        int d = normalize_dim(_dim, _vars[0].rank());
        shape_t s = _vars[0].shape();
        array_t<int64_t> sizes = make_array<int64_t>(_vars.size());
        int64_t total = 0;
        for (const var<T> &v : _vars) {
            shape_t vs = v.shape();
            EML_DL_CHECK(vs.size() == s.size(), "cat: shape %s and %s", EML_SHAPE(vs), EML_SHAPE(s));
            vs[size_t(d)] = s[size_t(d)];
            EML_DL_CHECK(vs == s, "cat: shape %s and %s", EML_SHAPE(v.shape()), EML_SHAPE(_vars[0].shape()));
            sizes.push(v.size(d));
            total += v.size(d);
        }
        s[size_t(d)] = total;

        tensor<T> out = tensor<T>::empty(s, _vars[0].ctx());
        int64_t start = 0;
        for (size_t i = 0; i < _vars.size(); ++i) {
            out.narrow(d, start, sizes[i]).copy_(_vars[i].value());
            start += sizes[i];
        }

        return detail::make_op_n(out, _vars, "cat",
            [=](const tensor<T> &g, const bool *need){
                array_t<tensor<T>> gs = make_array<tensor<T>>(sizes.size());
                int64_t st = 0;
                for (size_t i = 0; i < sizes.size(); ++i) {
                    gs.push(need[i] ? g.narrow(d, st, sizes[i]).contiguous() : tensor<T>{});
                    st += sizes[i];
                }
                return gs;
            });
    }//()

    template<typename T> var<T> cat(std::initializer_list<var<T>> _vars, int _dim)
    {
        array_t<var<T>> a = make_array<var<T>>(_vars.size());
        for (const var<T> &v : _vars)
            a.push(v);
        return cat(a, _dim);
    }//()




//======================================================================================================================
//----CONVOLUTION AND POOLING  (NCHW)
//======================================================================================================================

    /// (N, C, H, W) -> (N * OH * OW, C * KH * KW), see conv_ops.h
    template<typename T> var<T> im2col(const var<T> &_x, const conv2d_geometry &_g)
    {
        return detail::make_op(im2col(_x.value(), _g), {&_x}, "im2col",
            [=](const tensor<T> &g, const bool*){ return detail::grads<T>(col2im(g, _g)); });
    }//()


    /// _x (N, C, H, W), _weight (OC, C, KH, KW), _bias (OC) or undefined -> (N, OC, OH, OW)
    template<typename T> var<T> conv2d(const var<T> &_x, const var<T> &_weight, const var<T> &_bias,
                                       int64_t _stride = 1, int64_t _padding = 0, int64_t _dilation = 1)
    {
        EML_DL_CHECK(_weight.rank() == 4 && _x.rank() == 4 && _weight.size(1) == _x.size(1),
                     "conv2d: input %s and weight %s", EML_SHAPE(_x.shape()), EML_SHAPE(_weight.shape()));
        const int64_t oc = _weight.size(0);
        conv2d_geometry g{_x.shape(), _weight.size(2), _weight.size(3), _stride, _padding, _dilation};

        var<T> cols = im2col(_x, g);                                            // (N*OH*OW, C*KH*KW)
        var<T> w2   = transpose(reshape(_weight, {oc, -1}), 0, 1);              // (C*KH*KW, OC)
        var<T> out  = matmul(cols, w2);                                         // (N*OH*OW, OC)
        if (_bias.defined())
            out = out + _bias;
        out = reshape(out, {g.n, g.oh, g.ow, oc});
        return reshape(permute(out, {0, 3, 1, 2}), {g.n, oc, g.oh, g.ow});     // reshape makes it contiguous
    }//()


    template<typename T> var<T> max_pool2d(const var<T> &_x, int64_t _kernel, int64_t _stride = 0, int64_t _padding = 0)
    {
        conv2d_geometry g{_x.shape(), _kernel, _kernel, _stride > 0 ? _stride : _kernel, _padding};
        tensor<int64_t> index;
        tensor<T> y = max_pool2d(_x.value(), g, index);
        return detail::make_op(y, {&_x}, "max_pool2d",
            [=](const tensor<T> &gr, const bool*){
                return detail::grads<T>(max_pool2d_backward(gr, index, g));
            });
    }//()


    /// mean of each channel: (N, C, H, W) -> (N, C)
    template<typename T> var<T> global_avg_pool2d(const var<T> &_x)
    {
        return mean(_x, {2, 3}, false);
    }//()




//======================================================================================================================
//----DROPOUT
//======================================================================================================================

    /// with probability _p an element becomes 0, the others are divided by 1 - p (the mean does not change).
    /// _seed chooses the elements: give a different seed at every step
    template<typename T> var<T> dropout(const var<T> &_x, T _p, uint64_t _seed, bool _training = true)
    {
        if (!_training || _p <= T(0))
            return _x;
        if (_p >= T(1))
            return _x * T(0);

        T scale = T(1) / (T(1) - _p);
        tensor<T> mask = map(tensor<T>::uniform(_x.shape(), T(0), T(1), _seed, _x.ctx()),
                             [=](T u){ return u >= _p ? scale : T(0); });
        return _x * var<T>{mask};
    }//()



}//eml::dl

#endif //EDERA_MATH_DL_AUTOGRAD_H
