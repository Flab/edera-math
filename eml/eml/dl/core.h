//
// Created by Fabio Gagliardi on 12/4/2026.
//
// the base of the deep learning part, without the C++ standard library containers:
//
//  - errors:      EML_DL_CHECK / EML_DL_FAIL print a message and abort (like edera, nothing throws)
//  - ref_ptr:     shared ownership with an intrusive counter (in place of std::shared_ptr)
//  - unique_fn:   a callable that owns its function object (in place of std::function)
//  - rng:         a small random generator (in place of <random>)
//  - shape_t:     the dimensions of a tensor, at most max_rank, inside the object (edera::xarray)
//  - arrays:      edera::darray for the host data, edera::dstring for the names
//
// the headers of the standard library kept are the ones that edera uses too: language support
// (<utility>, <type_traits>, <initializer_list>, <limits>, <new>), threads (<mutex>, <atomic>)
// and the C library (<cstdio>, <cstdlib>, <cstring>, <cmath>)
//

#ifndef EDERA_MATH_DL_CORE_H
#define EDERA_MATH_DL_CORE_H

#include "edera/array/dyn_array.h"
#include "edera/array/fix_array.h"
#include "edera/strings/dyn_string.h"
#include "edera/strings/fix_string.h"

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <type_traits>
#include <utility>



namespace eml::dl{



//======================================================================================================================
//----ERRORS
//======================================================================================================================

    namespace detail{

        /// prints the message with the place of the error, then aborts. cold and not inlined:
        /// a check costs only a compare and a jump in the function that does it
        [[noreturn]] __attribute__((cold, noinline, format(printf, 4, 5)))
        inline void fail(const char *_file, int _line, const char *_function, const char *_format, ...)
        {
            std::fprintf(stderr, "----EML ERROR----\n\t");
            va_list args;
            va_start(args, _format);
            std::vfprintf(stderr, _format, args);
            va_end(args);
            std::fprintf(stderr, "\n\tFUNCTION: %s\n\tFILE: %s\n\tLINE: %d\n", _function, _file, _line);
            std::fflush(stderr);
            std::abort();
        }//()

    }//detail

}//eml::dl


/// aborts with a printf-style message when the condition is false (also in Release)
#define EML_DL_CHECK(cond, ...)                                                                  \
    do {                                                                                         \
        if (__builtin_expect(!(cond), 0))                                                        \
            ::eml::dl::detail::fail(__FILE__, __LINE__, __PRETTY_FUNCTION__, __VA_ARGS__);       \
    } while (0)

/// aborts with a printf-style message
#define EML_DL_FAIL(...) ::eml::dl::detail::fail(__FILE__, __LINE__, __PRETTY_FUNCTION__, __VA_ARGS__)



namespace eml::dl{



//======================================================================================================================
//----REF_PTR  (intrusive reference counting)
//======================================================================================================================

    /// base of the objects owned by ref_ptr: the counter is inside the object
    class ref_counted
    {
    public:
        ref_counted() = default;
        ref_counted(const ref_counted&) {}                          // a copy is a new object: counter 0
        ref_counted& operator =(const ref_counted&) { return *this; }

        int32_t ref_count() const { return m_refs.load(std::memory_order_relaxed); }

    protected:
        ~ref_counted() = default;                                   // deleted only through ref_ptr

    private:
        template<typename> friend class ref_ptr;
        mutable std::atomic<int32_t> m_refs{0};
    };//----


    /// shared ownership of a T derived from ref_counted; the object is deleted as T
    /// (a base class needs a virtual destructor, as with delete)
    template<typename T>
    class ref_ptr
    {
    public:
        ref_ptr() = default;
        ref_ptr(std::nullptr_t) {}

        /// takes a new object (from new): make_ref is the usual way
        explicit ref_ptr(T *_p) :m_p{_p} { acquire(); }

        ref_ptr(const ref_ptr &_o) :m_p{_o.m_p} { acquire(); }
        ref_ptr(ref_ptr &&_o) noexcept :m_p{_o.m_p} { _o.m_p = nullptr; }

        /// from a derived class
        template<typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
        ref_ptr(const ref_ptr<U> &_o) :m_p{_o.get()} { acquire(); }

        template<typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
        ref_ptr(ref_ptr<U> &&_o) noexcept :m_p{_o.release_ownership()} {}

        ~ref_ptr() { release(); }

        ref_ptr& operator =(const ref_ptr &_o)
        {
            ref_ptr tmp{_o};
            swap(tmp);
            return *this;
        }//()

        ref_ptr& operator =(ref_ptr &&_o) noexcept
        {
            ref_ptr tmp{std::move(_o)};
            swap(tmp);
            return *this;
        }//()

        void swap(ref_ptr &_o) noexcept { T *t = m_p; m_p = _o.m_p; _o.m_p = t; }
        void reset() { ref_ptr{}.swap(*this); }

        T* get()         const { return m_p; }
        T& operator *()  const { return *m_p; }
        T* operator ->() const { return m_p; }
        explicit operator bool() const { return m_p != nullptr; }

        bool operator ==(const ref_ptr &_o) const { return m_p == _o.m_p; }
        bool operator !=(const ref_ptr &_o) const { return m_p != _o.m_p; }
        bool operator ==(std::nullptr_t) const { return m_p == nullptr; }
        bool operator !=(std::nullptr_t) const { return m_p != nullptr; }

        /// gives the pointer without decrementing (for the move between types)
        T* release_ownership() { T *p = m_p; m_p = nullptr; return p; }

    private:
        void acquire()
        {
            if (m_p)
                static_cast<const ref_counted*>(m_p)->m_refs.fetch_add(1, std::memory_order_relaxed);
        }//()

        void release()
        {
            if (m_p && static_cast<const ref_counted*>(m_p)->m_refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
                delete m_p;
            m_p = nullptr;
        }//()

        T *m_p = nullptr;
    };//----


    template<typename T, typename... Args> ref_ptr<T> make_ref(Args&&... _args)
    {
        return ref_ptr<T>{new T(std::forward<Args>(_args)...)};
    }//()




//======================================================================================================================
//----UNIQUE_FN  (a callable that owns its function object, move only)
//======================================================================================================================

    template<typename Sig> class unique_fn;

    template<typename R, typename... Args>
    class unique_fn<R(Args...)>
    {
    public:
        unique_fn() = default;
        unique_fn(std::nullptr_t) {}

        template<typename F, typename = std::enable_if_t<!std::is_same_v<std::decay_t<F>, unique_fn>>>
        unique_fn(F &&_f) :m_call{new holder<std::decay_t<F>>{std::forward<F>(_f)}} {}

        unique_fn(unique_fn &&_o) noexcept :m_call{_o.m_call} { _o.m_call = nullptr; }
        unique_fn& operator =(unique_fn &&_o) noexcept
        {
            if (this != &_o) {
                delete m_call;
                m_call = _o.m_call;
                _o.m_call = nullptr;
            }
            return *this;
        }//()

        unique_fn(const unique_fn&) = delete;
        unique_fn& operator =(const unique_fn&) = delete;

        ~unique_fn() { delete m_call; }

        unique_fn& operator =(std::nullptr_t) { delete m_call; m_call = nullptr; return *this; }

        explicit operator bool() const { return m_call != nullptr; }

        R operator ()(Args... _args) const
        {
            EML_DL_CHECK(m_call != nullptr, "unique_fn: empty function called");
            return m_call->call(std::forward<Args>(_args)...);
        }//()

    private:
        struct base
        {
            virtual ~base() = default;
            virtual R call(Args... _args) = 0;
        };//----

        template<typename F> struct holder final : base
        {
            F f;
            explicit holder(F &&_f) :f{std::move(_f)} {}
            explicit holder(const F &_f) :f{_f} {}
            R call(Args... _args) override { return f(std::forward<Args>(_args)...); }
        };//----

        base *m_call = nullptr;
    };//----




//======================================================================================================================
//----RANDOM  (splitmix64: the same sequence on every machine)
//======================================================================================================================

    namespace detail{

        constexpr uint64_t splitmix64(uint64_t _x)
        {
            _x += 0x9E3779B97F4A7C15ull;
            _x = (_x ^ (_x >> 30)) * 0xBF58476D1CE4E5B9ull;
            _x = (_x ^ (_x >> 27)) * 0x94D049BB133111EBull;
            return _x ^ (_x >> 31);
        }//()

    }//detail


    /// random numbers on the host
    class rng
    {
    public:
        explicit rng(uint64_t _seed = 0) :m_state{_seed} {}

        uint64_t next() { return detail::splitmix64(m_state++); }

        /// uniform in [0, _n), without the bias of the modulo
        uint64_t below(uint64_t _n)
        {
            if (_n <= 1)
                return 0;
            const uint64_t limit = ~uint64_t(0) - (~uint64_t(0) % _n);
            uint64_t v;
            do { v = next(); } while (v >= limit);
            return v % _n;
        }//()

        /// uniform in [0, 1)
        double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }

        /// normal distribution (Box-Muller)
        double normal(double _mean = 0.0, double _stddev = 1.0)
        {
            double u1 = 1.0 - uniform();                     // (0, 1]: log is finite
            double u2 = uniform();
            return _mean + _stddev * __builtin_sqrt(-2.0 * __builtin_log(u1)) * __builtin_cos(6.283185307179586 * u2);
        }//()

        /// Fisher-Yates
        template<typename V> void shuffle(V *_data, size_t _n)
        {
            for (size_t i = _n; i > 1; --i) {
                size_t j = size_t(below(i));
                V t = std::move(_data[i - 1]);
                _data[i - 1] = std::move(_data[j]);
                _data[j] = std::move(t);
            }
        }//()

    private:
        uint64_t m_state;
    };//----




//======================================================================================================================
//----ARRAYS AND STRINGS
//======================================================================================================================

    template<typename T> using array_t = edera::darray<T>;
    using string_t = edera::dstring;


    /// an empty darray with room for _n elements (at least 1: edera does not reserve 0)
    template<typename T> array_t<T> make_array(size_t _n)
    {
        array_t<T> a;
        a.reserve(_n > 0 ? _n : 1);
        return a;
    }//()

    /// _n value-initialized elements (zero for numbers); empty if _n is 0
    template<typename T> array_t<T> filled_array(size_t _n)
    {
        return _n > 0 ? array_t<T>(_n) : array_t<T>{};
    }//()

    /// the values of a braced list
    template<typename T> array_t<T> make_array(std::initializer_list<T> _values)
    {
        array_t<T> a = make_array<T>(_values.size());
        for (const T &v : _values)
            a.push(v);
        return a;
    }//()


    /// a dstring with printf formatting
    __attribute__((format(printf, 1, 2)))
    inline string_t format(const char *_format, ...)
    {
        char small[256];
        va_list args;
        va_start(args, _format);
        int n = std::vsnprintf(small, sizeof(small), _format, args);
        va_end(args);
        EML_DL_CHECK(n >= 0, "format: bad format string");
        if (size_t(n) < sizeof(small))
            return string_t{small};

        array_t<char> big = make_array<char>(size_t(n) + 1);
        for (int i = 0; i <= n; ++i)
            big.push('\0');
        va_start(args, _format);
        std::vsnprintf(big.data(), size_t(n) + 1, _format, args);
        va_end(args);
        return string_t{big.data()};
    }//()


    /// sorts a small array (insertion sort)
    template<typename V> void small_sort(V *_data, size_t _n)
    {
        for (size_t i = 1; i < _n; ++i) {
            V v = std::move(_data[i]);
            size_t j = i;
            for (; j > 0 && v < _data[j - 1]; --j)
                _data[j] = std::move(_data[j - 1]);
            _data[j] = std::move(v);
        }
    }//()


    template<typename V> constexpr const V& max_of(const V &_a, const V &_b) { return _a < _b ? _b : _a; }
    template<typename V> constexpr const V& min_of(const V &_a, const V &_b) { return _b < _a ? _b : _a; }




//======================================================================================================================
//----FILES
//======================================================================================================================

    namespace detail{

        /// closes the file at the end of the scope
        struct file_guard
        {
            std::FILE *f;
            ~file_guard() { if (f) std::fclose(f); }
        };//----

        /// a problem with a file: prints the reason and returns false
        __attribute__((format(printf, 1, 2)))
        inline bool io_error(const char *_format, ...)
        {
            std::fprintf(stderr, "eml::dl: ");
            va_list args;
            va_start(args, _format);
            std::vfprintf(stderr, _format, args);
            va_end(args);
            std::fprintf(stderr, "\n");
            return false;
        }//()

    }//detail




//======================================================================================================================
//----SHAPE
//======================================================================================================================

    constexpr int max_rank = 8;


    /// the dimensions of a tensor: up to max_rank values inside the object, no allocation
    class shape_t : public edera::xarray<int64_t, size_t(max_rank)>
    {
        using base = edera::xarray<int64_t, size_t(max_rank)>;

    public:
        shape_t() = default;

        shape_t(std::initializer_list<int64_t> _dims)
        {
            EML_DL_CHECK(_dims.size() <= size_t(max_rank), "shape: rank %zu greater than %d", _dims.size(), max_rank);
            for (int64_t d : _dims)
                push(d);
        }//()

        shape_t(const int64_t *_dims, size_t _n)
        {
            EML_DL_CHECK(_n <= size_t(max_rank), "shape: rank %zu greater than %d", _n, max_rank);
            for (size_t i = 0; i < _n; ++i)
                push(_dims[i]);
        }//()

        int rank() const { return int(size()); }

        int64_t numel() const
        {
            int64_t n = 1;
            for (int64_t d : *this)
                n *= d;
            return n;
        }//()

        int64_t back() const { return (*this)[size() - 1]; }

        void push_back(int64_t _d)
        {
            EML_DL_CHECK(!full(), "shape: rank greater than %d", max_rank);
            push(_d);
        }//()

        /// removes the dimension _i
        void erase(size_t _i)
        {
            shape_t s;
            for (size_t k = 0; k < size(); ++k)
                if (k != _i)
                    s.push((*this)[k]);
            *this = s;
        }//()

        /// the first _n dimensions
        shape_t prefix(size_t _n) const { return shape_t{data(), min_of(_n, size())}; }

        /// this shape followed by _o
        shape_t concat(const shape_t &_o) const
        {
            shape_t s = *this;
            for (int64_t d : _o)
                s.push_back(d);
            return s;
        }//()

        bool operator ==(const shape_t &_o) const
        {
            if (size() != _o.size())
                return false;
            for (size_t i = 0; i < size(); ++i)
                if ((*this)[i] != _o[i])
                    return false;
            return true;
        }//()

        bool operator !=(const shape_t &_o) const { return !(*this == _o); }

        /// "(2, 3)"
        edera::xstring<200> str() const
        {
            edera::xstring<200> s{"("};
            for (size_t i = 0; i < size(); ++i) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), i ? ", %lld" : "%lld", (long long)(*this)[i]);
                s.append(buf);
            }
            s.append(")");
            return s;
        }//()
    };//----


    /// "(2, 3)": for the error messages, valid until the end of the full expression
    #define EML_SHAPE(s_) ((s_).str().c_str())



}//eml::dl

#endif //EDERA_MATH_DL_CORE_H
