//
// Created by Fabio Gagliardi on 2/27/2017.
//

#ifndef EDERA_MATH_COMMON_MATH_H
#define EDERA_MATH_COMMON_MATH_H

#include "config.h"

#include <limits>
#include <cmath>


namespace eml {


//======================================================================================================================
//----CONSTANT VALUES
//======================================================================================================================

    namespace kns {
        //----[infinity]
        template<typename T> inline constexpr T epsilon  = std::numeric_limits<T>::epsilon();
        template<typename T> inline constexpr T infinity = std::numeric_limits<T>::infinity();
        //----[lowest]
        template<typename T> inline constexpr T lowest_value_type = std::numeric_limits<T>::lowest();
        template<typename T> inline constexpr T min_value_type    = std::numeric_limits<T>::min();
        //----[max]
        template<typename T> inline constexpr T max_value_type    = std::numeric_limits<T>::max();

        //----[pi]
        template<typename T> inline constexpr T pi   = T(3.14159265358979323846);
        template<typename T> inline constexpr T pi_2 = T(1.57079632679489661923);
        template<typename T> inline constexpr T pi_4 = T(0.78539816339744830962);

        //----[phi] old names of pi, kept for compatibility
        template<typename T> inline constexpr T phi   = pi<T>;
        template<typename T> inline constexpr T phi_2 = pi_2<T>;
        template<typename T> inline constexpr T phi_4 = pi_4<T>;

        template<typename T> inline constexpr T golden_ratio = T(1.61803398874989484820);
    }//[]



//======================================================================================================================
//----TRIGONOMETRIC FUNCTION
//======================================================================================================================
    template<typename T>
    constexpr T deg_to_rad(T a) {
        return (a * kns::pi<T>) / T(180);
    }//()
    template<typename T>
    constexpr T rad_to_deg(T a) {
        return (a * T(180)) / kns::pi<T>;
    }//()

    using std::cos;
    using std::sin;
    using std::tan;
    using std::acos;
    using std::asin;
    using std::atan;
    using std::atan2;

    template<typename T>
    constexpr T cotan(T x) {
        return tan(kns::pi_2<T> - x);
    }//()


//======================================================================================================================
//----HIPERBOLIC FUNCTION
//======================================================================================================================

    using std::cosh;
    using std::sinh;
    using std::tanh;
    using std::acosh;
    using std::asinh;
    using std::atanh;

//======================================================================================================================
//----EXPONENTIAL FUNCTION
//======================================================================================================================

    using std::exp;
    using std::frexp;
    using std::ldexp;
    using std::log;
    using std::log10;
    using std::ilogb;
    using std::log1p;
    using std::log2;
    using std::logb;
    using std::modf;
    using std::exp2;
    using std::expm1;
    using std::scalbn;
    using std::scalbln;

//======================================================================================================================
//----POW FUNCTION
//======================================================================================================================

    template<typename T>
    constexpr T square(const T &t) {
        return (t * t);
    }//()
    template<typename T>
    constexpr T cube(const T &t) {
        return (t * t * t);
    }//()
    using std::pow;
    using std::sqrt;
    using std::cbrt;
    using std::hypot;



//======================================================================================================================
//----ROUNDINT AND REMAINDER FUNCTION
//======================================================================================================================

    using std::ceil;
    using std::floor;
    using std::fmod;
    using std::trunc;
    using std::round;
    using std::lround;
    using std::llround;
    using std::rint;
    using std::lrint;
    using std::llrint;
    using std::nearbyint;
    using std::remainder;
    using std::remquo;


    template<typename T>
    constexpr T clamp(T val, T lw, T up) {
        return (val < lw) ? lw : ((up < val) ? up : val);
    }//()

    template<typename T>
    constexpr T range(T val, T lw, T up, T r1, T r2) {
        if (std::islessequal(val, lw))
            return r1;
        else if (std::isgreaterequal(val, up))
            return r2;
        return val;
    }//()

    template<typename T>
    constexpr T range_closed(T val, T lw, T up, T r1, T r2) {
        if (std::isless(val, lw))
            return r1;
        else if (std::isgreater(val, up))
            return r2;
        return val;
    }//()




//======================================================================================================================
//----DEVICE COORDINATES
//======================================================================================================================

    template<typename T>
    constexpr T ndc_x(T width, T x) { return ((T(2) * x) / width) - T(1); }

    template<typename T>
    constexpr T ndc_y(T height, T y) { return T(1) - (T(2) * y) / height; }

    template<typename T>
    constexpr T ndc_x(T x) { return ((T(2) * x)) - T(1); }

    template<typename T>
    constexpr T ndc_y(T y) { return T(1) - (T(2) * y); }




//======================================================================================================================
//----COMPARE
//======================================================================================================================

    template<typename T>
    constexpr const T& min(const T &a, const T &b) { return (b < a) ? b : a; }

    template<typename T>
    constexpr const T& max(const T &a, const T &b) { return (a < b) ? b : a; }

    using std::isnan;
    using std::isinf;
    using std::isunordered;


    // equal within a tolerance relative to the magnitude of the values
    // (absolute near zero), so it works both for small and for large numbers
    template<typename T>
    constexpr bool isequal(T a, T b) {
        if constexpr (std::numeric_limits<T>::is_integer) {
            return a == b;
        } else {
            T aa = std::abs(a), ab = std::abs(b);
            T scale = T(1);
            if (scale < aa) scale = aa;
            if (scale < ab) scale = ab;
            return std::abs(a - b) <= T(4) * std::numeric_limits<T>::epsilon() * scale;
        }
    }//()

    using std::isgreater;
    using std::isgreaterequal;
    using std::isless;
    using std::islessequal;



//======================================================================================================================
//----SIGN FUNCTION
//======================================================================================================================

    using std::abs;

    template<typename T>
    constexpr int sign(const T &t) {
        return ((t < 0) ? -1 : ((t > 0) ? 1 : 0));
    }//()



//======================================================================================================================
//----QUADRATIC EQUATION (a*x^2 + b*x + c = 0)
//======================================================================================================================

    // returns the number of real roots (0, 1 or 2): _x1 >= _x2 when there are two
    template<typename T>
    constexpr uint32_t quadratic(T a, T b, T c, T &_x1, T &_x2) {
        if (std::isless(std::numeric_limits<T>::epsilon(), std::abs(a))) {
            T delta = b * b - T(4) * a * c;
            if (T(0) < delta) {
                delta = std::sqrt(delta);
                T r1 = T(0.5) * (-b + delta) / a;
                T r2 = T(0.5) * (-b - delta) / a;
                _x1 = (r1 < r2) ? r2 : r1;
                _x2 = (r1 < r2) ? r1 : r2;
                return 2;
            }//--
            if (delta < T(0)) {
                return 0;
            }
            _x1 = _x2 = T(-0.5) * b / a;
            return 1;
        }//-

        if (std::isless(std::numeric_limits<T>::epsilon(), std::abs(b))) {
            _x1 = _x2 = -c / b;
            return 1;
        }
        return 0;
    }//()




//======================================================================================================================
//----HASH FUNCCTIONS
//======================================================================================================================

    // http://www.cs.yorku.ca/~oz/hash.html
    template<typename T>
    constexpr T hash_sdbm(const char *_str) {
        T hs = 0;
        unsigned char ch = '\0';
        while ((ch = static_cast<unsigned char>(*_str++)))
            hs = T(ch) + (hs << 6) + (hs << 16) - hs;
        return hs;
    }//()


    template<typename T>
    constexpr bool is_prime(T val) {
        if (val < T(2))
            return false;
        for (T i = T(2); (i * i) <= val; ++i) {
            if ((val % i) == 0)
                return false;
        }//-
        return true;
    }//()


    template<typename T>
    constexpr T next_prime_num(T val) {
        T i = val;
        while (!is_prime(i))
            ++i;
        return i;
    }//()



}//{}

#endif //EDERA_MATH_COMMON_MATH_H
