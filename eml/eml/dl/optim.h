//
// Created by Fabio Gagliardi on 12/4/2026.
//
// optimizers: they change the parameters in place with their gradients
//
//  typical step:  opt.zero_grad();  loss = ...;  loss.backward();  opt.step();
//
//  the parameters must be contiguous tensors (the layers create them so);
//  a parameter without gradient (not reached by backward) is skipped
//
//  one buffer: the optimizer moves the values of all its parameters into one block of device memory
//  (parameter_buffer()) and every var becomes a view of its part, so the modules do not notice. the states
//  (the moments of Adam, the velocity of SGD) are blocks with the same layout. a step is one kernel for all
//  the parameters, not one for each: a table with the pointers to the gradients and the sizes goes to the
//  device (one asynchronous copy), every thread finds its parameter in it with a binary search.
//  (the table is not in the arguments of the kernel: indexed at run time it would be copied into the
//  private memory of every thread, 1000 times slower)
//  a tensor taken with value() before the optimizer was built still refers to the old memory; a value
//  replaced afterwards (p.value() = ...) is copied back into the buffer at the next step
//

#ifndef EDERA_MATH_DL_OPTIM_H
#define EDERA_MATH_DL_OPTIM_H

#include "eml/dl/autograd.h"

#include <cmath>
#include <initializer_list>



namespace eml::dl{



//======================================================================================================================
//----OPTIMIZER
//======================================================================================================================

    namespace detail {

        /// a parameter with a gradient in a fused update: the table of them goes to the device every step
        template<typename T> struct fused_entry
        {
            const T *grad;
            int64_t  offset;        ///< of the parameter in the buffers of the optimizer
            int64_t  start;         ///< the elements of the parameters before it in the table
        };//----

    }//detail


    template<typename T>
    class optimizer
    {
    public:
        explicit optimizer(array_t<var<T>> _params, T _lr) :m_lr{_lr}
        {
            m_params = make_array<var<T>>(_params.size());
            for (const var<T> &p : _params) {
                EML_DL_CHECK(p.requires_grad() && p.is_leaf(), "optimizer: the parameters must be leaves with requires_grad");
                EML_DL_CHECK(p.value().is_contiguous(), "optimizer: the parameters must be contiguous");
                EML_DL_CHECK(p.value().ctx() == _params[0].value().ctx(), "optimizer: the parameters are on different contexts");
                bool seen = false;                       // the same parameter twice (tied weights): once
                for (const var<T> &q : m_params)
                    seen |= q.node() == p.node();
                if (!seen)
                    m_params.push_expand(p);
            }
            build_buffer();
        }//()

        /// the vars of a braced list
        static array_t<var<T>> list(std::initializer_list<var<T>> _params)
        {
            array_t<var<T>> a = make_array<var<T>>(_params.size());
            for (const var<T> &p : _params)
                a.push(p);
            return a;
        }//()

        optimizer(const optimizer&) = delete;
        optimizer& operator =(const optimizer&) = delete;

        virtual ~optimizer()
        {
            for (sycl::event &e : m_ring_event)         // the host tables must outlive their copies
                e.wait();
            if (m_table)                                // back to the cache: the queue is in order
                m_buffer.ctx()->allocator().deallocate(m_table, m_table_bytes);
        }//()

        virtual void step() = 0;

        void zero_grad()
        {
            for (var<T> &p : m_params)
                p.zero_grad();
        }//()

        T    lr() const     { return m_lr; }
        void set_lr(T _lr)  { m_lr = _lr; }

        const array_t<var<T>>& params() const { return m_params; }

        /// the values of all the parameters, one after the other (each aligned to 64 elements, zeros between)
        const tensor<T>& parameter_buffer() const { return m_buffer; }

    protected:
        /// where a parameter is in the buffers (and in the states with the same layout)
        struct slot
        {
            int64_t offset;
            int64_t numel;
        };//----

        /// a buffer of zeros with the layout of the parameters, for a state (moments, velocity)
        tensor<T> make_state() const
        {
            if (!m_buffer.defined())                    // no parameters
                return tensor<T>{};
            return tensor<T>::zeros({m_buffer.numel()}, m_buffer.ctx());
        }//()

        /// _f(i, g) for every element of every parameter with a gradient: i is its index in the buffers,
        /// g the value of the gradient. one copy of the table and one kernel for all the parameters
        template<typename F> void fused_update(F _f)
        {
            if (!m_buffer.defined())                    // no parameters
                return;
            sync_buffer();
            sycl::queue &q = m_buffer.queue();

            // the host table of this step: the copy of three steps ago has surely finished, it waits only then
            const int r = m_ring_next;
            m_ring_next = (m_ring_next + 1) % ring;
            m_ring_event[r].wait();
            array_t<entry> &tab = m_ring[r];
            tab.clear();

            array_t<tensor<T>> keep = make_array<tensor<T>>(m_params.size());     // the contiguous gradients
            int64_t total = 0;
            for (size_t i = 0; i < m_params.size(); ++i) {
                const tensor<T> &g0 = m_params[i].grad();
                if (!g0.defined() || m_slots[i].numel == 0)
                    continue;
                // the gradients of the leaves are contiguous (backward makes them so): a copy only if not.
                // a temporary copy can be released at once: the in-order queue runs the kernel before the
                // allocator gives the same memory to the next one
                keep.push_expand(g0.is_contiguous() ? g0 : g0.contiguous());
                tab.push_expand(entry{keep[keep.size() - 1].data(), m_slots[i].offset, total});
                total += m_slots[i].numel;
            }
            if (total == 0)
                return;

            const int count = int(tab.size());
            m_ring_event[r] = q.memcpy(m_table, tab.data(), tab.size() * sizeof(entry));
            const entry *t = m_table;
            q.parallel_for(sycl::range<1>(size_t(total)), [=](sycl::id<1> it){
                const int64_t j = int64_t(it[0]);
                int lo = 0, hi = count - 1;                 // the last entry with start <= j
                while (lo < hi) {
                    const int mid = (lo + hi + 1) / 2;
                    if (t[mid].start <= j)
                        lo = mid;
                    else
                        hi = mid - 1;
                }
                const int64_t local = j - t[lo].start;
                _f(t[lo].offset + local, t[lo].grad[local]);
            });
        }//()

        array_t<var<T>>     m_params;
        T                   m_lr;
        tensor<T>           m_buffer;
        array_t<slot>       m_slots;

    private:
        using entry = detail::fused_entry<T>;
        static constexpr int ring = 3;

        array_t<entry>      m_ring[ring];               ///< host tables, valid until their copy has finished
        sycl::event         m_ring_event[ring];
        int                 m_ring_next = 0;
        entry*              m_table = nullptr;          ///< the table on the device
        size_t              m_table_bytes = 0;

        static int64_t aligned(int64_t _n) { return (_n + 63) / 64 * 64; }

        /// the values move into one buffer, the vars become views of it
        void build_buffer()
        {
            m_slots = make_array<slot>(m_params.size());
            int64_t total = 0;
            for (const var<T> &p : m_params) {
                m_slots.push(slot{total, p.value().numel()});
                total += aligned(p.value().numel());
            }
            if (m_params.size() == 0)
                return;
            m_buffer = tensor<T>::zeros({total}, m_params[0].value().ctx());
            for (size_t i = 0; i < m_params.size(); ++i)
                rebind(i);

            m_table_bytes = m_params.size() * sizeof(entry);
            m_table = static_cast<entry*>(m_buffer.ctx()->allocator().allocate(m_table_bytes));
            for (array_t<entry> &t : m_ring)
                t = make_array<entry>(m_params.size());
        }//()

        /// copies the value of the parameter _i into its slot and makes the var a view of the slot
        void rebind(size_t _i)
        {
            tensor<T> &v = m_params[_i].value();
            const slot &s = m_slots[_i];
            EML_DL_CHECK(v.numel() == s.numel && v.ctx() == m_buffer.ctx() && v.is_contiguous(),
                         "optimizer: the parameter %d changed size, context or layout (%s)", int(_i), EML_SHAPE(v.shape()));
            tensor<T> view = m_buffer.narrow(0, s.offset, s.numel).reshape(v.shape());
            if (s.numel > 0)
                view.copy_(v);
            v = view;
        }//()

        /// a value replaced from outside (p.value() = ...) goes back into the buffer: only a pointer
        /// comparison when nothing changed
        void sync_buffer()
        {
            for (size_t i = 0; i < m_params.size(); ++i)
                if (m_slots[i].numel > 0 && m_params[i].value().data() != m_buffer.data() + m_slots[i].offset)
                    rebind(i);
        }//()
    };//----




//======================================================================================================================
//----SGD
//======================================================================================================================

    /// v = momentum * v + (g + weight_decay * w);  w -= lr * v   (nesterov: w -= lr * (g + momentum * v))
    template<typename T>
    class SGD : public optimizer<T>
    {
    public:
        SGD(array_t<var<T>> _params, T _lr, T _momentum = T(0), T _weight_decay = T(0), bool _nesterov = false)
            :optimizer<T>{std::move(_params), _lr}
            ,m_momentum{_momentum}, m_weight_decay{_weight_decay}, m_nesterov{_nesterov}
        {
            if (m_momentum != T(0))
                m_velocity = this->make_state();
        }//()

        SGD(std::initializer_list<var<T>> _params, T _lr, T _momentum = T(0), T _weight_decay = T(0), bool _nesterov = false)
            :SGD(optimizer<T>::list(_params), _lr, _momentum, _weight_decay, _nesterov)
        {}//()

        void step() override
        {
            no_grad_guard ng;
            const T lr = this->m_lr, mom = m_momentum, wd = m_weight_decay;
            const bool nesterov = m_nesterov;
            if (!this->m_buffer.defined())
                return;
            T *w = this->m_buffer.data();

            if (mom == T(0)) {
                this->fused_update([=](int64_t i, T g){
                    w[i] -= lr * (g + wd * w[i]);
                });
                return;
            }

            T *vel = m_velocity.data();
            this->fused_update([=](int64_t i, T g){
                T gi = g + wd * w[i];
                T v  = mom * vel[i] + gi;
                vel[i] = v;
                w[i] -= lr * (nesterov ? gi + mom * v : v);
            });
        }//()

    private:
        T                      m_momentum;
        T                      m_weight_decay;
        bool                   m_nesterov;
        tensor<T>              m_velocity;             ///< with the layout of the parameter buffer
    };//----




//======================================================================================================================
//----ADAM
//======================================================================================================================

    /// Adam (Kingma & Ba); with decoupled = true the weight decay is the one of AdamW
    template<typename T>
    class Adam : public optimizer<T>
    {
    public:
        Adam(array_t<var<T>> _params, T _lr = T(1e-3), T _beta1 = T(0.9), T _beta2 = T(0.999), T _eps = T(1e-8),
             T _weight_decay = T(0), bool _decoupled = false)
            :optimizer<T>{std::move(_params), _lr}
            ,m_beta1{_beta1}, m_beta2{_beta2}, m_eps{_eps}, m_weight_decay{_weight_decay}, m_decoupled{_decoupled}
            ,m_m{this->make_state()}, m_v{this->make_state()}
        {}//()

        Adam(std::initializer_list<var<T>> _params, T _lr = T(1e-3), T _beta1 = T(0.9), T _beta2 = T(0.999),
             T _eps = T(1e-8), T _weight_decay = T(0), bool _decoupled = false)
            :Adam(optimizer<T>::list(_params), _lr, _beta1, _beta2, _eps, _weight_decay, _decoupled)
        {}//()

        void step() override
        {
            no_grad_guard ng;
            ++m_t;
            const T b1 = m_beta1, b2 = m_beta2, eps = m_eps, wd = m_weight_decay, lr = this->m_lr;
            const bool decoupled = m_decoupled;
            // the bias corrections are computed on the host in double
            const T c1 = T(1.0 / (1.0 - std::pow(double(b1), double(m_t))));
            const T c2 = T(1.0 / (1.0 - std::pow(double(b2), double(m_t))));

            if (!this->m_buffer.defined())
                return;
            T *w = this->m_buffer.data();
            T *mp = m_m.data();
            T *vp = m_v.data();
            this->fused_update([=](int64_t i, T g){
                if (decoupled)
                    w[i] -= lr * wd * w[i];
                else
                    g += wd * w[i];
                T m = b1 * mp[i] + (T(1) - b1) * g;
                T v = b2 * vp[i] + (T(1) - b2) * g * g;
                mp[i] = m;
                vp[i] = v;
                w[i] -= lr * (m * c1) / (sycl::sqrt(v * c2) + eps);
            });
        }//()

        int64_t steps() const { return m_t; }

    private:
        T                      m_beta1, m_beta2, m_eps, m_weight_decay;
        bool                   m_decoupled;
        int64_t                m_t = 0;
        tensor<T>              m_m, m_v;               ///< with the layout of the parameter buffer
    };//----




//======================================================================================================================
//----GRADIENT CLIPPING
//======================================================================================================================

    /// scales all the gradients so that their total L2 norm is at most _max_norm; returns the norm before (waits)
    template<typename T> T clip_grad_norm(const array_t<var<T>> &_params, T _max_norm)
    {
        no_grad_guard ng;
        double total = 0;
        for (const var<T> &p : _params)
            if (p.grad().defined()) {
                const tensor<T> &g = p.grad();
                total += double(sum(g * g).item());
            }
        T norm = T(std::sqrt(total));
        if (norm > _max_norm && norm > T(0)) {
            T s = _max_norm / norm;
            for (const var<T> &p : _params)
                if (p.grad().defined())
                    p.node()->grad = p.grad() * s;
        }
        return norm;
    }//()



    template<typename T> T clip_grad_norm(std::initializer_list<var<T>> _params, T _max_norm)
    {
        return clip_grad_norm(optimizer<T>::list(_params), _max_norm);
    }//()



}//eml::dl

#endif //EDERA_MATH_DL_OPTIM_H
