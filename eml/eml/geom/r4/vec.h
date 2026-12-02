//
// Created by Fabio Gagliardi on 2/27/2017.
//

#ifndef EDERA_MATH_VEC_H
#define EDERA_MATH_VEC_H

#include "r4_types.h"
#include "eml/common_math.h"


namespace eml{


//======================================================================================================================
//----ABS
//======================================================================================================================

    template<typename T> constexpr vec2_t<T>  abs(vec2_t<T> _v)
    {
        return vec2_t<T>{std::abs(_v.x), std::abs(_v.y)};
    }//()

    template<typename T> constexpr vec3_t<T>  abs(vec3_t<T> _v)
    {
        return vec3_t<T>{std::abs(_v.x), std::abs(_v.y), std::abs(_v.z)};
    }//()

    template<typename T> constexpr vec4_t<T>  abs(vec4_t<T> _v)
    {
        return vec4_t<T>{std::abs(_v.x), std::abs(_v.y), std::abs(_v.z), std::abs(_v.w)};
    }//()




//======================================================================================================================
//----COMPARE  (per component: -1 equal, 0 different)
//======================================================================================================================

    template<typename T> constexpr vec2_t<int>  compare(vec2_t<T> _a, vec2_t<T> _b)
    {
        // with double the comparison gives a mask of long: convert it
        return __builtin_convertvector(_a == _b, vec2_t<int>);
    }//()

    template<typename T> constexpr vec3_t<int>  compare(vec3_t<T> _a, vec3_t<T> _b)
    {
        // with double the comparison gives a mask of long: convert it
        return __builtin_convertvector(_a == _b, vec3_t<int>);
    }//()

    template<typename T> constexpr vec4_t<int>  compare(vec4_t<T> _a, vec4_t<T> _b)
    {
        // with double the comparison gives a mask of long: convert it
        return __builtin_convertvector(_a == _b, vec4_t<int>);
    }//()




//======================================================================================================================
//----ISEQUAL (exact)  |  ALMOST EQUAL (absolute threshold)
//======================================================================================================================
#define EML_THRESHOLD_COMPARE  T(0.000001)

    template<typename T> constexpr bool isequal(vec2_t<T> _a, vec2_t<T> _b)
    {
        vec2_t<int> r = __builtin_convertvector(_a == _b, vec2_t<int>);
        return (r.x + r.y) == -2;
    }//()
    template<typename T> constexpr bool almost_equal(vec2_t<T> _a, vec2_t<T> _b, T t = EML_THRESHOLD_COMPARE)
    {
        vec2_t<int> r = __builtin_convertvector(abs<T>(_a - _b) < vec2_t<T>{t, t}, vec2_t<int>);
        return (r.x + r.y) == -2;
    }//()


    template<typename T> constexpr bool isequal(vec3_t<T> _a, vec3_t<T> _b)
    {
        vec3_t<int> r = __builtin_convertvector(_a == _b, vec3_t<int>);
        return (r.x + r.y + r.z) == -3;
    }//()
    template<typename T> constexpr bool almost_equal(vec3_t<T> _a, vec3_t<T> _b, T t = EML_THRESHOLD_COMPARE)
    {
        vec3_t<int> r = __builtin_convertvector(abs<T>(_b - _a) < vec3_t<T>{t, t, t}, vec3_t<int>);
        return (r.x + r.y + r.z) == -3;
    }//()


    template<typename T> constexpr bool isequal(vec4_t<T> _a, vec4_t<T> _b)
    {
        vec4_t<int> r = __builtin_convertvector(_a == _b, vec4_t<int>);
        return (r.x + r.y + r.z + r.w) == -4;
    }//()
    template<typename T> constexpr bool almost_equal(vec4_t<T> _a, vec4_t<T> _b, T t = EML_THRESHOLD_COMPARE)
    {
        vec4_t<int> r = __builtin_convertvector(abs<T>(_a - _b) < vec4_t<T>{t, t, t, t}, vec4_t<int>);
        return (r.x + r.y + r.z + r.w) == -4;
    }//()

#undef EML_THRESHOLD_COMPARE




//======================================================================================================================
//----DOT
//======================================================================================================================

    template<typename T> constexpr T dot(vec4_t<T> a, vec4_t<T> b)
    {
        vec4_t<T> tmp = a * b;
        return tmp.x + tmp.y + tmp.z + tmp.w;
    }//()

    template<typename T> constexpr T dot(vec3_t<T> a, vec3_t<T> b)
    {
        vec3_t<T> tmp = a * b;
        return tmp.x + tmp.y + tmp.z;
    }//()

    template<typename T> constexpr T dot(vec2_t<T> a, vec2_t<T> b)
    {
        vec2_t<T> tmp = a * b;
        return tmp.x + tmp.y;
    }//()




//======================================================================================================================
//----CROSS
//======================================================================================================================

    template<typename T> constexpr vec3_t<T> cross(vec3_t<T> a, vec3_t<T> b)
    {
        return  (a.yzx * b.zxy) - ( b.yzx * a.zxy);
    }//()




//======================================================================================================================
//----LENGTH SQUARE
//======================================================================================================================

    template<typename T> constexpr T length_sq(vec4_t<T> a) { return dot(a, a); }
    template<typename T> constexpr T length_sq(vec3_t<T> a) { return dot(a, a); }
    template<typename T> constexpr T length_sq(vec2_t<T> a) { return dot(a, a); }




//======================================================================================================================
//----LENGTH
//======================================================================================================================

    template<typename T> constexpr T length(vec4_t<T> a) { return eml::sqrt(dot(a, a)); }
    template<typename T> constexpr T length(vec3_t<T> a) { return eml::sqrt(dot(a, a)); }
    template<typename T> constexpr T length(vec2_t<T> a) { return eml::sqrt(dot(a, a)); }




//======================================================================================================================
//----DISTANCE SQUARE
//======================================================================================================================

    template<typename T> constexpr T distance_sq(vec4_t<T> a, vec4_t<T> b) { return length_sq(b - a); }
    template<typename T> constexpr T distance_sq(vec3_t<T> a, vec3_t<T> b) { return length_sq(b - a); }
    template<typename T> constexpr T distance_sq(vec2_t<T> a, vec2_t<T> b) { return length_sq(b - a); }



//======================================================================================================================
//----DISTANCE
//======================================================================================================================

    template<typename T> constexpr T distance(vec4_t<T> a, vec4_t<T> b) { return eml::sqrt(distance_sq(a, b)); }
    template<typename T> constexpr T distance(vec3_t<T> a, vec3_t<T> b) { return eml::sqrt(distance_sq(a, b)); }
    template<typename T> constexpr T distance(vec2_t<T> a, vec2_t<T> b) { return eml::sqrt(distance_sq(a, b)); }




//======================================================================================================================
//----NORMALIZE
//======================================================================================================================

    template<typename T> constexpr vec2_t<T> normalize(vec2_t<T> _v) { return _v / length(_v); }
    template<typename T> constexpr vec3_t<T> normalize(vec3_t<T> _v) { return _v / length(_v); }
    template<typename T> constexpr vec4_t<T> normalize(vec4_t<T> _v) { return _v / length(_v); }




//======================================================================================================================
//----TRIPLE PRODUCT  (a x b) . c
//======================================================================================================================

    template<typename T> constexpr T triple_product(vec4_t<T> a, vec4_t<T> b, vec4_t<T> c)
    {
        return dot(cross<T>(a.xyz, b.xyz), c.xyz);
    }//()

    template<typename T> constexpr T triple_product(vec3_t<T> a, vec3_t<T> b, vec3_t<T> c)
    {
        return dot(cross(a, b), c);
    }//()




//======================================================================================================================
//----SEPARATING AXIS THEOREM CROSS PRODUCT
//======================================================================================================================

    // axis for the separating axis test between the edges (_pt0, _pt1) and (_pt2, _p):
    // when the edges are parallel returns an axis perpendicular to both, zero when it does not exist
    template<typename T> constexpr vec3_t<T> cross_sat(vec3_t<T> _pt0,
                                                       vec3_t<T> _pt1,
                                                       vec3_t<T> _pt2,
                                                       vec3_t<T> _p)
    {
        vec3_t<T> dist = _pt0 - _pt1;
        vec3_t<T> crs  = cross(dist, _pt2 - _p);

        if (!isequal(length_sq(crs), T(0)))
            return crs;

        vec3_t<T> axis = cross(dist, _pt2 - _pt0);
        crs = cross(dist, axis);
        if (!isequal(length_sq(crs), T(0)))
            return crs;

        return vec3_t<T>{};
    }//()

    template<typename T> constexpr vec3_t<T> cross_sat(vec3_t<T> _a, vec3_t<T> _b)
    {
        vec3_t<T> crs = cross(_a, _b);
        if (!isequal(length_sq(crs), T(0)))
            return crs;
        return vec3_t<T>{};
    }//()




//======================================================================================================================
//----ANGLE BETWEEN
//======================================================================================================================

#define ANGLE_BETWEEN_RAD  eml::acos( eml::clamp(dot(_a,_b) / (eml::sqrt(length_sq(_a) * length_sq(_b))), T(-1), T(1)) )
#define ANGLE_BETWEEN_DEG  rad_to_deg( angle_between_rad(_a,_b) )

    template<typename T> constexpr T angle_between_rad(vec2_t<T> _a, vec2_t<T> _b){return ANGLE_BETWEEN_RAD;}
    template<typename T> constexpr T angle_between_rad(vec3_t<T> _a, vec3_t<T> _b){return ANGLE_BETWEEN_RAD;}
    template<typename T> constexpr T angle_between_rad(vec4_t<T> _a, vec4_t<T> _b){return ANGLE_BETWEEN_RAD;}

    template<typename T> constexpr T angle_between_deg(vec2_t<T> _a, vec2_t<T> _b){return ANGLE_BETWEEN_DEG;}
    template<typename T> constexpr T angle_between_deg(vec3_t<T> _a, vec3_t<T> _b){return ANGLE_BETWEEN_DEG;}
    template<typename T> constexpr T angle_between_deg(vec4_t<T> _a, vec4_t<T> _b){return ANGLE_BETWEEN_DEG;}

#undef ANGLE_BETWEEN_DEG
#undef ANGLE_BETWEEN_RAD




//======================================================================================================================
//----PROJECTION  (projection of a onto b)
//======================================================================================================================

    template<typename T> constexpr vec2_t<T> projection(vec2_t<T> _a, vec2_t<T> _b) {return _b * (dot(_a,_b) / length_sq(_b));}
    template<typename T> constexpr vec3_t<T> projection(vec3_t<T> _a, vec3_t<T> _b) {return _b * (dot(_a,_b) / length_sq(_b));}
    template<typename T> constexpr vec4_t<T> projection(vec4_t<T> _a, vec4_t<T> _b) {return _b * (dot(_a,_b) / length_sq(_b));}



//======================================================================================================================
//----PERPENDICULAR  (component of a perpendicular to b)
//======================================================================================================================

    template<typename T> constexpr vec2_t<T> perpendicular(vec2_t<T> _a, vec2_t<T> _b){return _a - projection(_a, _b);}
    template<typename T> constexpr vec3_t<T> perpendicular(vec3_t<T> _a, vec3_t<T> _b){return _a - projection(_a, _b);}
    template<typename T> constexpr vec4_t<T> perpendicular(vec4_t<T> _a, vec4_t<T> _b){return _a - projection(_a, _b);}




//======================================================================================================================
//----REFLECTION  (n must be normalized)
//======================================================================================================================

    template<typename T> constexpr vec2_t<T> reflection(vec2_t<T> _v, vec2_t<T> _n) {return _v - (_n * (dot(_v, _n) * T(2)));}
    template<typename T> constexpr vec3_t<T> reflection(vec3_t<T> _v, vec3_t<T> _n) {return _v - (_n * (dot(_v, _n) * T(2)));}
    template<typename T> constexpr vec4_t<T> reflection(vec4_t<T> _v, vec4_t<T> _n) {return _v - (_n * (dot(_v, _n) * T(2)));}




//======================================================================================================================
//----CENTROID
//======================================================================================================================

#define CENTROID for(size_t i = 0; i < count; ++i) \
                    tmp += _vs[i];                  \
                 return tmp / T(count)

    template<typename T> constexpr vec2_t<T> centroid(const vec2_t<T> *_vs, size_t count) {vec2_t<T> tmp{}; CENTROID;}
    template<typename T> constexpr vec3_t<T> centroid(const vec3_t<T> *_vs, size_t count) {vec3_t<T> tmp{}; CENTROID;}
    template<typename T> constexpr vec4_t<T> centroid(const vec4_t<T> *_vs, size_t count) {vec4_t<T> tmp{}; CENTROID;}

#undef CENTROID




//======================================================================================================================
//----EXTREME POINTS  (per component minimum and maximum)
//======================================================================================================================

#define EXTREME_POINT(n)  for(size_t i = 0; i < count; ++i){              \
                              for(uint32_t j = 0; j < (n); ++j){          \
                                  T t = _pts[i][j];                       \
                                  if(eml::isless(t, _min[j]))             \
                                      _min[j] = t;                        \
                                  if(eml::isgreater(t, _max[j]))          \
                                      _max[j] = t;                        \
                              }                                           \
                          }

    template<typename T> constexpr void extreme_points(const vec2_t<T> *_pts, size_t count, vec2_t<T> &_min, vec2_t<T> &_max)
    {
        T inf = std::numeric_limits<T>::infinity();
        _min = vec2_t<T>{inf, inf};
        _max = vec2_t<T>{-inf, -inf};
        EXTREME_POINT(2)
    }//()

    template<typename T> constexpr void extreme_points(const vec3_t<T> *_pts, size_t count, vec3_t<T> &_min, vec3_t<T> &_max)
    {
        T inf = std::numeric_limits<T>::infinity();
        _min = vec3_t<T>{inf, inf, inf};
        _max = vec3_t<T>{-inf, -inf, -inf};
        EXTREME_POINT(3)
    }//()

    // _pts is an array of packed x,y,z values: count is the number of values (3 per point)
    template<typename T> constexpr void extreme_points(const T *_pts, size_t count, vec3_t<T> &_min, vec3_t<T> &_max)
    {
        T inf = std::numeric_limits<T>::infinity();
        _min = vec3_t<T>{inf, inf, inf};
        _max = vec3_t<T>{-inf, -inf, -inf};

        for(size_t i = 0; i + 2 < count; i += 3){
            for(uint32_t j = 0; j < 3; ++j){
                T t = _pts[i + j];
                if(eml::isless(t, _min[j]))
                    _min[j] = t;
                if(eml::isgreater(t, _max[j]))
                    _max[j] = t;
            }//--
        }//-
    }//()

#undef EXTREME_POINT




//======================================================================================================================
//----EXTREME POINTS ALONG DIRECTION  (the points with the minimum and maximum projection on _dir)
//======================================================================================================================

#define EXTREME_POINT_ALONG_DIRECTION T min = std::numeric_limits<T>::infinity();   \
                                      T max = -std::numeric_limits<T>::infinity();  \
                                      for(size_t i = 0; i < count; ++i){            \
                                          T proj = dot(_dir, _pts[i]);              \
                                          if(isless(proj, min)){                    \
                                            min = proj;                             \
                                            _min = _pts[i];                         \
                                          }                                         \
                                          if(isgreater(proj, max)){                 \
                                            max = proj;                             \
                                            _max = _pts[i];                         \
                                          }                                         \
                                      }

    template<typename T> constexpr void extreme_points_along_direction(const vec2_t<T> *_pts, size_t count, vec2_t<T> _dir,
                                                                       vec2_t<T> &_min, vec2_t<T> &_max)
    {
        EXTREME_POINT_ALONG_DIRECTION
    }//()

    template<typename T> constexpr void extreme_points_along_direction(const vec3_t<T> *_pts, size_t count, vec3_t<T> _dir,
                                                                       vec3_t<T> &_min, vec3_t<T> &_max)
    {
        EXTREME_POINT_ALONG_DIRECTION
    }//()

#undef EXTREME_POINT_ALONG_DIRECTION




//======================================================================================================================
//----SPHERICAL COORDINATES
//
//----theta = orizontal
//----phi   = vertical
//----rho   = radius
//======================================================================================================================


    template<typename T> constexpr vec3_t<T> spherical_coordinates_rad(T theta, T phi, T radius)
    {
        T sin_theta = eml::sin(theta);
        T cos_theta = eml::cos(theta);
        T sin_phi   = eml::sin(phi);
        T cos_phi   = eml::cos(phi);

        return vec3_t<T>{
                -sin_theta * cos_phi * radius,
                -sin_phi * radius,
                cos_theta * cos_phi * radius
        };//-
    }//()


    template<typename T> constexpr  vec3_t<T> spherical_coordinates_deg(T theta, T phi, T radius)
    {
        return spherical_coordinates_rad(deg_to_rad(theta), deg_to_rad(phi), radius);
    }//()




}//{}

#endif //EDERA_MATH_VEC_H
