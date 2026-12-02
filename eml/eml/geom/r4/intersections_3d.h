//
// Created by Fabio Gagliardi on 3/22/2017.
//

#ifndef EDERA_MATH_INTERSECTIONS_3D_H
#define EDERA_MATH_INTERSECTIONS_3D_H

#include "frustum.h"
#include "bounding_boxes.h"
#include "line.h"
#include "rectangle.h"
#include "triangle.h"
#include "plane.h"
#include "sphere.h"
#include "ray.h"
#include "axis.h"


// the intersection(ray, shape) functions return the distance along the ray of the first hit, -1 when there is no hit
// the planes satisfy dot(normal, p) == distance (see plane_t)

namespace eml{



//======================================================================================================================
//----RAY and SPHERE
//======================================================================================================================

    template<typename T> constexpr  T intersection(const ray_t<T> &_ray, const sphere_t<T> &_sphere)
    {
        vec3_t<T> dist = _sphere.position - _ray.origin;

        T radius2 = _sphere.radius * _sphere.radius;
        T distLn2 = length_sq(dist);
        T projLn  = dot(dist, _ray.direction);

        T b2 = radius2 - (distLn2 - (projLn * projLn));
        if (eml::isless(b2, T(0)))
            return T(-1);

        T t = eml::sqrt(b2);

        // the origin is inside the sphere
        if (eml::isless(distLn2, radius2))
            return projLn + t;

        // the sphere is behind the ray
        if (eml::isless(projLn - t, T(0)))
            return T(-1);

        return projLn - t;
    }//()

    template<typename T> constexpr  bool hit(const ray_t<T>  &_ray, const sphere_t<T>  &_sphere)
    {
        return eml::isgreaterequal(intersection(_ray, _sphere), T(0));
    }//()




//======================================================================================================================
//----RAY and AABBOX
//======================================================================================================================

    template<typename T> constexpr  T intersection(const ray_t<T>  &_ray, const aabb_t<T>  &_aabb)
    {
        vec3_t<T> min = aabb_t<T> ::min(_aabb);
        vec3_t<T> max = aabb_t<T> ::max(_aabb);

        // a zero component of the direction gives +-infinity: the slab test still works
        T s1 = (min.x - _ray.origin.x) / _ray.direction.x;
        T s2 = (max.x - _ray.origin.x) / _ray.direction.x;
        T s3 = (min.y - _ray.origin.y) / _ray.direction.y;
        T s4 = (max.y - _ray.origin.y) / _ray.direction.y;
        T s5 = (min.z - _ray.origin.z) / _ray.direction.z;
        T s6 = (max.z - _ray.origin.z) / _ray.direction.z;

        T tmin = eml::max(eml::max(eml::min(s1, s2), eml::min(s3, s4)), eml::min(s5, s6));
        T tmax = eml::min(eml::min(eml::max(s1, s2), eml::max(s3, s4)), eml::max(s5, s6));

        if (isless(tmax, T(0)))
            return T(-1);
        if (isgreater(tmin, tmax))
            return T(-1);
        if (isless(tmin, T(0)))
            return tmax;
        return tmin;
    }//()

    template<typename T> constexpr  bool hit(const ray_t<T>  &_ray, const aabb_t<T>  &_aabb)
    {
        return eml::isgreaterequal(intersection(_ray, _aabb), T(0));
    }//()




//======================================================================================================================
//----RAY and ORIENTED BOUNDING BOX
//======================================================================================================================

    template<typename T> constexpr  T intersection(const ray_t<T>  &_ray, const obb_t<T>  &_obb)
    {
        vec3_t<T> dist = _obb.position - _ray.origin;

        vec3_t<T> axes[] = {_obb.orientation.x, _obb.orientation.y, _obb.orientation.z};
        T size[] = {_obb.size.x, _obb.size.y, _obb.size.z};

        T s[6] = {T(0), T(0), T(0), T(0), T(0), T(0)};

        for (uint32_t i = 0; i < 3; ++i) {
            T f = dot(axes[i], _ray.direction);
            T e = dot(axes[i], dist);

            if (eml::isequal(f, T(0))) {
                // the ray is parallel to the slab: it must start inside it
                if (eml::isgreater(-e - size[i], T(0)) || eml::isless(-e + size[i], T(0)))
                    return T(-1);
                f = T(0.00001);
            }//--

            s[i * 2]     = (e + size[i]) / f;
            s[i * 2 + 1] = (e - size[i]) / f;
        }//-

        T tmin = eml::max(eml::max(eml::min(s[0], s[1]), eml::min(s[2], s[3])), eml::min(s[4], s[5]));
        T tmax = eml::min(eml::min(eml::max(s[0], s[1]), eml::max(s[2], s[3])), eml::max(s[4], s[5]));

        if (eml::isless(tmax, T(0)))
            return T(-1);
        if (eml::isgreater(tmin, tmax))
            return T(-1);
        if (eml::isless(tmin, T(0)))
            return tmax;
        return tmin;
    }//()

    template<typename T> constexpr  bool hit(const ray_t<T>  &_ray, const obb_t<T>  &_obb)
    {
        return eml::isgreaterequal(intersection(_ray, _obb), T(0));
    }//()




//======================================================================================================================
//----RAY and PLANE  (only the front side of the plane is hit)
//======================================================================================================================

    template<typename T> constexpr  T intersection(const ray_t<T>  &_ray, const plane_t<T>  &_plane)
    {
        T nd = dot(_ray.direction, _plane.normal);
        T np = dot(_ray.origin, _plane.normal);

        if (eml::isgreaterequal(nd, T(0)))
            return T(-1);

        T t = (_plane.distance - np) / nd;
        if (eml::isgreaterequal(t, T(0)))
            return t;

        return T(-1);
    }//()

    template<typename T> constexpr  bool hit(const ray_t<T>  &_ray, const plane_t<T>  &_plane)
    {
        return eml::isgreaterequal(intersection(_ray, _plane), T(0));
    }//()




//======================================================================================================================
//----RAY and POINT
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const ray_t<T>  &_ray, vec3_t<T> _point)
    {
        vec3_t<T> d = _point - _ray.origin;
        T ln2 = length_sq(d);
        if (isequal(ln2, T(0)))
            return true;

        // the point is on the ray when it is in the same direction
        return eml::abs(dot(d / eml::sqrt(ln2), _ray.direction) - T(1)) < T(0.000001);
    }//()


    template<typename T> constexpr  vec3_t<T> closest(const ray_t<T>  &_ray, vec3_t<T> _point)
    {
        T t = dot(_point - _ray.origin, _ray.direction);
        return _ray.origin + (_ray.direction * eml::max(t, T(0)));
    }//()




//======================================================================================================================
//----POINT and TRIANGLE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const triangle_t<T>  &_triangle, vec3_t<T> _point)
    {
        vec3_t<T> a = _triangle.a - _point;
        vec3_t<T> b = _triangle.b - _point;
        vec3_t<T> c = _triangle.c - _point;

        vec3_t<T> normalPAB = cross(a, b);
        vec3_t<T> normalPCA = cross(c, a);
        vec3_t<T> normalPBC = cross(b, c);

        // inside if the three normals point the same way: all three pairs are checked,
        // otherwise a point on the extension of an edge (one normal zero) was inside
        return !isless(dot(normalPBC, normalPCA), T(0)) &&
               !isless(dot(normalPBC, normalPAB), T(0)) &&
               !isless(dot(normalPCA, normalPAB), T(0));
    }//()

    template<typename T> constexpr  bool intersection(vec3_t<T> _point, const triangle_t<T>  &_triangle)
    {
        return intersection(_triangle, _point);
    }//()




//======================================================================================================================
//----RAY and TRIANGLE
//======================================================================================================================

    template<typename T> constexpr  T intersection(const ray_t<T>  &_ray, const triangle_t<T>  &_triangle)
    {
        plane_t<T>  pl = plane_t<T>::create(_triangle.a, _triangle.b, _triangle.c);

        // the triangle is hit from both sides
        T nd = dot(_ray.direction, pl.normal);
        if (eml::isequal(nd, T(0)))
            return T(-1);

        T t = (pl.distance - dot(_ray.origin, pl.normal)) / nd;
        if (eml::isless(t, T(0)))
            return T(-1);

        vec3_t<T> coords = barycentric_coordinates(_triangle, ray_t<T>::end_point(_ray, t));

        T eps = T(0.00001);
        bool inside = isgreaterequal(coords.x, -eps) && isgreaterequal(coords.y, -eps) && isgreaterequal(coords.z, -eps) &&
                      islessequal(coords.x, T(1) + eps) && islessequal(coords.y, T(1) + eps) && islessequal(coords.z, T(1) + eps);

        return inside ? t : T(-1);
    }//()

    template<typename T> constexpr  bool hit(const ray_t<T>  &_ray, const triangle_t<T>  &_triangle)
    {
        return eml::isgreaterequal(intersection(_ray, _triangle), T(0));
    }//()




//======================================================================================================================
//----POINT and LINE
//======================================================================================================================

    template<typename T> constexpr  vec3_t<T> closest(vec3_t<T> _point, const line_t<T> &_line)
    {
        vec3_t<T> l = _line.p1 - _line.p0;

        T t = dot(_point - _line.p0, l) / dot(l, l);
        t = eml::clamp(t, T(0), T(1));

        return _line.p0 + l * t;
    }//()

    template<typename T> constexpr  vec3_t<T> closest(const line_t<T> &_line, vec3_t<T> _point)
    {
        return closest(_point, _line);
    }//()


    template<typename T> constexpr  bool intersection(const line_t<T> &_line, vec3_t<T> _point)
    {
        T dist = length_sq(closest(_point, _line) - _point);
        return isequal(dist, T(0));
    }//()

    template<typename T> constexpr  bool intersection(vec3_t<T> _point, const line_t<T> &_line)
    {
        return intersection(_line, _point);
    }//()




//======================================================================================================================
//----POINT and SPHERE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(vec3_t<T> _point, const sphere_t<T>  &_sphere)
    {
        return islessequal(length_sq(_point - _sphere.position),
                           _sphere.radius * _sphere.radius);
    }//()

    template<typename T> constexpr  bool intersection(const sphere_t<T>  &_sphere, vec3_t<T> _point)
    {
        return intersection(_point, _sphere);
    }//()


    template<typename T> constexpr  vec3_t<T> closest(vec3_t<T> _point, const sphere_t<T>  &_sphere)
    {
        return (normalize(_point - _sphere.position) * _sphere.radius) + _sphere.position;
    }//()

    template<typename T> constexpr  vec3_t<T> closest(const sphere_t<T>  &_sphere, vec3_t<T> _point)
    {
        return closest(_point, _sphere);
    }//()




//======================================================================================================================
//----POINT and AXIS ALIGNED BOUNDING BOX
//======================================================================================================================

    template<typename T> constexpr  bool intersection(vec3_t<T> _point, const aabb_t<T>  &_aabb)
    {
        vec3_t<T> min = aabb_t<T> ::min(_aabb);
        vec3_t<T> max = aabb_t<T> ::max(_aabb);

        return (eml::isgreaterequal(_point.x, min.x) && eml::islessequal(_point.x, max.x)) &&
               (eml::isgreaterequal(_point.y, min.y) && eml::islessequal(_point.y, max.y)) &&
               (eml::isgreaterequal(_point.z, min.z) && eml::islessequal(_point.z, max.z));
    }//()

    template<typename T> constexpr  bool intersection(const aabb_t<T>  &_aabb, vec3_t<T> _point)
    {
        return intersection(_point, _aabb);
    }//()


    template<typename T> constexpr  vec3_t<T> closest(vec3_t<T> _point, const aabb_t<T>  &_aabb)
    {
        vec3_t<T> min = aabb_t<T> ::min(_aabb);
        vec3_t<T> max = aabb_t<T> ::max(_aabb);

        return vec3_t<T>{eml::clamp(_point.x, min.x, max.x),
                         eml::clamp(_point.y, min.y, max.y),
                         eml::clamp(_point.z, min.z, max.z)};
    }//()

    template<typename T> constexpr  vec3_t<T> closest(const aabb_t<T>  &_aabb, vec3_t<T> _point)
    {
        return closest(_point, _aabb);
    }//()




//======================================================================================================================
//----POINT and ORIENTED BOUNDING BOX
//======================================================================================================================

    template<typename T> constexpr  bool intersection(vec3_t<T> _point, const obb_t<T>  &_obb)
    {
        vec3_t<T> dir = _point - _obb.position;

        vec3_t<T> axes[] = {_obb.orientation.x, _obb.orientation.y, _obb.orientation.z};
        T size[] = {_obb.size.x, _obb.size.y, _obb.size.z};

        for (uint32_t i = 0; i < 3; ++i) {
            T dist = dot(dir, axes[i]);
            if (eml::isgreater(dist, size[i]) || eml::isless(dist, -size[i]))
                return false;
        }//-
        return true;
    }//()

    template<typename T> constexpr  bool intersection(const obb_t<T>  &_obb, vec3_t<T> _point)
    {
        return intersection(_point, _obb);
    }//()



    template<typename T> constexpr  vec3_t<T> closest(vec3_t<T> _point, const obb_t<T>  &_obb)
    {
        vec3_t<T> result = _obb.position;
        vec3_t<T> dir = _point - _obb.position;

        vec3_t<T> axes[] = {_obb.orientation.x, _obb.orientation.y, _obb.orientation.z};
        T size[] = {_obb.size.x, _obb.size.y, _obb.size.z};

        for (uint32_t i = 0; i < 3; ++i) {
            T dist = eml::clamp(dot(dir, axes[i]), -size[i], size[i]);
            result += axes[i] * dist;
        }//-

        return result;
    }//()

    template<typename T> constexpr  vec3_t<T> closest(const obb_t<T>  &_obb, vec3_t<T> _point)
    {
        return closest(_point, _obb);
    }//()




//======================================================================================================================
//----POINT and PLANE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(vec3_t<T> _point, const plane_t<T>  &_plane)
    {
        return eml::abs(plane_t<T>::test_point(_plane, _point)) < T(0.000001);
    }//()

    template<typename T> constexpr  bool intersection(const plane_t<T>  &_plane, vec3_t<T> _point)
    {
        return intersection(_point, _plane);
    }//()


    template<typename T> constexpr  vec3_t<T> closest(const plane_t<T>  &_plane, vec3_t<T> _point)
    {
        T distance = plane_t<T>::test_point(_plane, _point);
        return _point - (_plane.normal * distance);
    }//()

    template<typename T> constexpr  vec3_t<T> closest(vec3_t<T> _point, const plane_t<T>  &_plane)
    {
        return closest(_plane, _point);
    }//()


    // 1 in front of the plane, -1 behind, 0 on the plane
    template<typename T> constexpr  int32_t classify(const plane_t<T>  &_plane, vec3_t<T> _point)
    {
        T d = plane_t<T>::test_point(_plane, _point);

        if (isgreater(d, T(0)))
            return 1;
        if (isless(d, T(0)))
            return -1;
        return 0;
    }//()

    template<typename T> constexpr  int32_t classify(vec3_t<T> _point, const plane_t<T>  &_plane)
    {
        return classify(_plane, _point);
    }//()




//======================================================================================================================
//----LINE and SPHERE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const line_t<T> &_line, const sphere_t<T>  &_sphere)
    {
        T dist = length_sq(_sphere.position - closest(_sphere.position, _line));

        T r2 = _sphere.radius * _sphere.radius;
        return islessequal(dist, r2);
    }//()

    template<typename T> constexpr  bool intersection(const sphere_t<T>  &_sphere, const line_t<T> &_line)
    {
        return intersection(_line, _sphere);
    }//()




//======================================================================================================================
//----LINE and AABB
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const line_t<T> &_line, const aabb_t<T>  &_aabb)
    {
        if (intersection(_line.p0, _aabb) || intersection(_line.p1, _aabb))
            return true;

        ray_t<T>  r{_line.p0, normalize(_line.p1 - _line.p0)};
        T t = intersection(r, _aabb);
        return isgreaterequal(t, T(0)) && islessequal(t * t, length_sq(_line));
    }//()

    template<typename T> constexpr  bool intersection(const aabb_t<T>  &_aabb, const line_t<T> &_line)
    {
        return intersection(_line, _aabb);
    }//()




//======================================================================================================================
//----LINE and OBB
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const line_t<T> &_line, const obb_t<T>  &_obb)
    {
        if (intersection(_line.p0, _obb) || intersection(_line.p1, _obb))
            return true;

        ray_t<T>  r{_line.p0, normalize(_line.p1 - _line.p0)};
        T t = intersection(r, _obb);
        return isgreaterequal(t, T(0)) && islessequal(t * t, length_sq(_line));
    }//()

    template<typename T> constexpr  bool intersection(const obb_t<T>  &_obb, const line_t<T> &_line)
    {
        return intersection(_line, _obb);
    }//()




//======================================================================================================================
//----LINE and PLANE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const line_t<T> &_line, const plane_t<T>  &_plane)
    {
        T d0 = plane_t<T>::test_point(_plane, _line.p0);
        T d1 = plane_t<T>::test_point(_plane, _line.p1);

        // the end points are on different sides (or on the plane)
        return islessequal(d0 * d1, T(0));
    }//()

    template<typename T> constexpr  bool intersection(const plane_t<T>  &_plane, const line_t<T> &_line)
    {
        return intersection(_line, _plane);
    }//()


    // 1 in front of the plane, -1 behind, 0 crosses the plane
    template<typename T> constexpr  int32_t classify(const plane_t<T>  &_plane, const line_t<T> &_line)
    {
        T d0 = plane_t<T>::test_point(_plane, _line.p0);
        T d1 = plane_t<T>::test_point(_plane, _line.p1);

        if (isgreater(d0, T(0)) && isgreater(d1, T(0)))
            return 1;
        if (isless(d0, T(0)) && isless(d1, T(0)))
            return -1;
        return 0;
    }//()

    template<typename T> constexpr  int32_t classify(const line_t<T> &_line, const plane_t<T>  &_plane)
    {
        return classify(_plane, _line);
    }//()




//======================================================================================================================
//----SPHERE and SPHERE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const sphere_t<T>  &_a, const sphere_t<T>  &_b)
    {
        T r  = _a.radius + _b.radius;
        return eml::islessequal(distance_sq(_a.position, _b.position), r * r);
    }//()




//======================================================================================================================
//----SPHERE and AXIS ALIGNED BOUNDING BOX
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const sphere_t<T>  &_sphere, const aabb_t<T>  &_aabb)
    {
        vec3_t<T> cl = closest(_sphere.position, _aabb);

        T r2 = _sphere.radius * _sphere.radius;
        return eml::islessequal(length_sq(_sphere.position - cl), r2);
    }//()

    template<typename T> constexpr  bool intersection(const aabb_t<T>  &_aabb, const sphere_t<T>  &_sphere)
    {
        return intersection(_sphere, _aabb);
    }//()




//======================================================================================================================
//----SPHERE and ORIENTED BOUNDING BOX
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const sphere_t<T>  &_sphere, const obb_t<T>  &_obb)
    {
        vec3_t<T> cl = closest(_sphere.position, _obb);

        T r2 = _sphere.radius * _sphere.radius;
        return islessequal(length_sq(_sphere.position - cl), r2);
    }//()

    template<typename T> constexpr  bool intersection(const obb_t<T>  &_obb, const sphere_t<T>  &_sphere)
    {
        return intersection(_sphere, _obb);
    }//()




//======================================================================================================================
//----SPHERE and PLANE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const sphere_t<T>  &_sphere, const plane_t<T>  &_plane)
    {
        return islessequal(eml::abs(plane_t<T>::test_point(_plane, _sphere.position)), _sphere.radius);
    }//()


    template<typename T> constexpr  bool intersection(const plane_t<T>  &_plane, const sphere_t<T>  &_sphere)
    {
        return intersection(_sphere, _plane);
    }//()




//======================================================================================================================
//----AABB - AABB
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const aabb_t<T>  &_a, const aabb_t<T>  &_b)
    {
        vec3_t<T> minA = aabb_t<T> ::min(_a);
        vec3_t<T> maxA = aabb_t<T> ::max(_a);
        vec3_t<T> minB = aabb_t<T> ::min(_b);
        vec3_t<T> maxB = aabb_t<T> ::max(_b);


        return (islessequal(minA.x, maxB.x) && isgreaterequal(maxA.x, minB.x)) &&
               (islessequal(minA.y, maxB.y) && isgreaterequal(maxA.y, minB.y)) &&
               (islessequal(minA.z, maxB.z) && isgreaterequal(maxA.z, minB.z));
    }//()


    // true when _a is completely inside _b
    template<typename T> constexpr  bool is_inside(const aabb_t<T>  &_a, const aabb_t<T>  &_b)
    {
        vec3_t<T> minA = aabb_t<T> ::min(_a);
        vec3_t<T> maxA = aabb_t<T> ::max(_a);

        return intersection(minA, _b) && intersection(maxA, _b);
    }//()




//======================================================================================================================
//----AABB - OBB
//======================================================================================================================

    template<typename T> constexpr  bool proj_overlap(const aabb_t<T>  &_aabb, const obb_t<T>  &_obb, vec3_t<T> _axis)
    {
        axis_proj_t<T>  a = axis_proj_t<T> ::interval(_aabb, _axis);
        axis_proj_t<T>  b = axis_proj_t<T> ::interval(_obb, _axis);

        return islessequal(b.min, a.max) && islessequal(a.min, b.max);
    }//()


    template<typename T> constexpr  bool intersection(const aabb_t<T>  &_aabb, const obb_t<T>  &_obb)
    {
        vec3_t<T> axis[15];
        axis[0] = vec3_t<T>{1, 0, 0};
        axis[1] = vec3_t<T>{0, 1, 0};
        axis[2] = vec3_t<T>{0, 0, 1};
        axis[3] = _obb.orientation.x;
        axis[4] = _obb.orientation.y;
        axis[5] = _obb.orientation.z;
        for (uint32_t i = 0; i < 3; ++i) {
            for (uint32_t j = 0; j < 3; ++j)
                axis[6 + i * 3 + j] = cross_sat(axis[i], axis[3 + j]);
        }//-

        for (uint32_t i = 0; i < 15; ++i) {
            if (!proj_overlap(_aabb, _obb, axis[i]))
                return false;
        }//-

        return true;
    }//()

    template<typename T> constexpr  bool intersection(const obb_t<T>  &_obb, const aabb_t<T>  &_aabb)
    {
        return intersection(_aabb, _obb);
    }//()




//======================================================================================================================
//----AABB - PLANE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const aabb_t<T>  &_aabb, const plane_t<T>  &_plane)
    {
        T proj = _aabb.size.x * eml::abs(_plane.normal.x) +
                 _aabb.size.y * eml::abs(_plane.normal.y) +
                 _aabb.size.z * eml::abs(_plane.normal.z);//<

        T dist = plane_t<T>::test_point(_plane, _aabb.position);

        return islessequal(eml::abs(dist), proj);
    }//()

    template<typename T> constexpr  bool intersection(const plane_t<T>  &_plane, const aabb_t<T>  &_aabb)
    {
        return intersection(_aabb, _plane);
    }//()




//======================================================================================================================
//----OBB and OBB
//======================================================================================================================

    template<typename T> constexpr  bool proj_overlap(const obb_t<T>  &_a, const obb_t<T>  &_b, vec3_t<T> _axis)
    {
        axis_proj_t<T>  a = axis_proj_t<T> ::interval(_a, _axis);
        axis_proj_t<T>  b = axis_proj_t<T> ::interval(_b, _axis);
        return islessequal(b.min, a.max) && islessequal(a.min, b.max);
    }//()

    template<typename T> constexpr  bool intersection(const obb_t<T>  &_a, const obb_t<T>  &_b)
    {
        vec3_t<T> axis[15];
        axis[0] = _a.orientation.x;
        axis[1] = _a.orientation.y;
        axis[2] = _a.orientation.z;
        axis[3] = _b.orientation.x;
        axis[4] = _b.orientation.y;
        axis[5] = _b.orientation.z;
        for (uint32_t i = 0; i < 3; ++i) {
            for (uint32_t j = 0; j < 3; ++j)
                axis[6 + i * 3 + j] = cross_sat(axis[i], axis[3 + j]);
        }//-

        for (uint32_t i = 0; i < 15; ++i) {
            if (!proj_overlap(_a, _b, axis[i]))
                return false;
        }//-
        return true;
    }//()




//======================================================================================================================
//----PLANE and PLANE  (true when they are not parallel)
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const plane_t<T>  &_a, const plane_t<T>  &_b)
    {
        vec3_t<T> tmp = cross(_a.normal, _b.normal);
        return !isequal(length_sq(tmp), T(0));
    }//()




//======================================================================================================================
//----PLANE and AABB  (0 intersects, < 0 behind the plane, > 0 in front: the value is the distance)
//======================================================================================================================

    template<typename T> constexpr  T classify(const plane_t<T>  &_plane, const aabb_t<T>  &_aabb)
    {
        T r = eml::abs(_aabb.size.x * _plane.normal.x) +
              eml::abs(_aabb.size.y * _plane.normal.y) +
              eml::abs(_aabb.size.z * _plane.normal.z);

        T d = plane_t<T>::test_point(_plane, _aabb.position);

        if (isless(eml::abs(d), r))
            return T(0);

        if (isless(d, T(0)))
            return d + r;

        return d - r;
    }//()

    template<typename T> constexpr  T classify(const aabb_t<T>  &_aabb, const plane_t<T>  &_plane)
    {
        return classify(_plane, _aabb);
    }//()




//======================================================================================================================
//----PLANE and OBB  (0 intersects, < 0 behind the plane, > 0 in front: the value is the distance)
//======================================================================================================================

    template<typename T> constexpr  T classify(const plane_t<T>  &_plane, const obb_t<T>  &_obb)
    {
        // the normal in the local space of the obb
        vec3_t<T> normal{dot(_plane.normal, _obb.orientation.x),
                         dot(_plane.normal, _obb.orientation.y),
                         dot(_plane.normal, _obb.orientation.z)};

        T r = eml::abs(_obb.size.x * normal.x) +
              eml::abs(_obb.size.y * normal.y) +
              eml::abs(_obb.size.z * normal.z);///<

        T d = plane_t<T>::test_point(_plane, _obb.position);

        if (isless(eml::abs(d), r))
            return T(0);

        if (isless(d, T(0)))
            return d + r;

        return d - r;
    }//()

    template<typename T> constexpr  T classify(const obb_t<T>  &_obb, const plane_t<T>  &_plane)
    {
        return classify(_plane, _obb);
    }//()




//======================================================================================================================
//----TRIANGLE and POINT
//======================================================================================================================

    template<typename T> constexpr  vec3_t<T> closest(vec3_t<T> _point, const triangle_t<T>  &_triangle)
    {
        plane_t<T>  pl = plane_t<T>::create(_triangle.a, _triangle.b, _triangle.c);
        vec3_t<T> cl = closest(_point, pl);

        if (intersection(_triangle, cl))
            return cl;

        vec3_t<T> t1 = closest(_point, line_t<T> {_triangle.a, _triangle.b});
        vec3_t<T> t2 = closest(_point, line_t<T> {_triangle.b, _triangle.c});
        vec3_t<T> t3 = closest(_point, line_t<T> {_triangle.c, _triangle.a});

        T len1 = length_sq(_point - t1);
        T len2 = length_sq(_point - t2);
        T len3 = length_sq(_point - t3);

        if (islessequal(len1, len2) && islessequal(len1, len3))
            return t1;
        if (islessequal(len2, len3))
            return t2;
        return t3;
    }//()

    template<typename T> constexpr  vec3_t<T> closest(const triangle_t<T>  &_triangle, vec3_t<T> _point)
    {
        return closest(_point, _triangle);
    }//()




//======================================================================================================================
//----TRIANGLE and SPHERE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const triangle_t<T>  &_triangle, const sphere_t<T>  &_sphere)
    {
        vec3_t<T> cl = closest(_sphere.position, _triangle);

        T len = length_sq(cl - _sphere.position);
        T r2 = _sphere.radius * _sphere.radius;

        return islessequal(len, r2);
    }//()

    template<typename T> constexpr  bool intersection(const sphere_t<T>  &_sphere, const triangle_t<T>  &_triangle)
    {
        return intersection(_triangle, _sphere);
    }//()




//======================================================================================================================
//----TRIANGLE and AABB
//======================================================================================================================

    template<typename T> constexpr  bool proj_overlap(const triangle_t<T>  &_triangle, const aabb_t<T>  &_aabb, vec3_t<T> _axis)
    {
        axis_proj_t<T>  a = axis_proj_t<T> ::interval(_aabb, _axis);
        axis_proj_t<T>  b = axis_proj_t<T> ::interval(_triangle, _axis);
        return islessequal(b.min, a.max) && islessequal(a.min, b.max);
    }//()


    template<typename T> constexpr  bool intersection(const triangle_t<T>  &_triangle, const aabb_t<T>  &_aabb)
    {
        vec3_t<T>  s0 = _triangle.b - _triangle.a;
        vec3_t<T>  s1 = _triangle.c - _triangle.b;
        vec3_t<T>  s2 = _triangle.a - _triangle.c;

        vec3_t<T>  a0{1, 0, 0};
        vec3_t<T>  a1{0, 1, 0};
        vec3_t<T>  a2{0, 0, 1};

        vec3_t<T>  axis[13] = {a0, a1, a2,
                               cross_sat(s0, s1),
                               cross_sat(a0, s0),
                               cross_sat(a0, s1),
                               cross_sat(a0, s2),
                               cross_sat(a1, s0),
                               cross_sat(a1, s1),
                               cross_sat(a1, s2),
                               cross_sat(a2, s0),
                               cross_sat(a2, s1),
                               cross_sat(a2, s2),};///<

        for (uint32_t i = 0; i < 13; ++i) {
            if (!proj_overlap(_triangle, _aabb, axis[i]))
                return false;
        }//-
        return true;
    }//()

    template<typename T> constexpr  bool intersection(const aabb_t<T>  &_aabb, const triangle_t<T>  &_triangle)
    {
        return intersection(_triangle, _aabb);
    }//()




//======================================================================================================================
//----TRIANGLE and OBB
//======================================================================================================================

    template<typename T> constexpr  bool proj_overlap(const triangle_t<T>  &_triangle, const obb_t<T>  &_obb, vec3_t<T> _axis)
    {
        axis_proj_t<T>  a = axis_proj_t<T> ::interval(_obb, _axis);
        axis_proj_t<T>  b = axis_proj_t<T> ::interval(_triangle, _axis);
        return islessequal(b.min, a.max) && islessequal(a.min, b.max);
    }//()


    template<typename T> constexpr  bool intersection(const triangle_t<T>  &_triangle, const obb_t<T>  &_obb)
    {
        vec3_t<T> s0 = _triangle.b - _triangle.a;
        vec3_t<T> s1 = _triangle.c - _triangle.b;
        vec3_t<T> s2 = _triangle.a - _triangle.c;


        vec3_t<T> axis[13] = {_obb.orientation.x,
                              _obb.orientation.y,
                              _obb.orientation.z,
                              cross_sat(s0, s1),
                              cross_sat(_obb.orientation.x, s0),
                              cross_sat(_obb.orientation.x, s1),
                              cross_sat(_obb.orientation.x, s2),
                              cross_sat(_obb.orientation.y, s0),
                              cross_sat(_obb.orientation.y, s1),
                              cross_sat(_obb.orientation.y, s2),
                              cross_sat(_obb.orientation.z, s0),
                              cross_sat(_obb.orientation.z, s1),
                              cross_sat(_obb.orientation.z, s2),
        };//-


        for (uint32_t i = 0; i < 13; ++i) {
            if (!proj_overlap(_triangle, _obb, axis[i]))
                return false;
        }//-
        return true;
    }//()

    template<typename T> constexpr  bool intersection(const obb_t<T>  &_obb, const triangle_t<T>  &_triangle)
    {
        return intersection(_triangle, _obb);
    }//()




//======================================================================================================================
//----TRIANGLE and PLANE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const triangle_t<T>  &_triangle, const plane_t<T>  &_plane)
    {
        T sa = plane_t<T>::test_point(_plane, _triangle.a);
        T sb = plane_t<T>::test_point(_plane, _triangle.b);
        T sc = plane_t<T>::test_point(_plane, _triangle.c);

        if (isgreater(sa, T(0)) && isgreater(sb, T(0)) && isgreater(sc, T(0)))
            return false;

        if (isless(sa, T(0)) && isless(sb, T(0)) && isless(sc, T(0)))
            return false;

        return true;
    }//()

    template<typename T> constexpr  bool intersection(const plane_t<T>  &_plane, const triangle_t<T>  &_triangle)
    {
        return intersection(_triangle, _plane);
    }//()




//======================================================================================================================
//----TRIANGLE and TRIANGLE
//======================================================================================================================

    template<typename T> constexpr  bool proj_overlap(const triangle_t<T>  &_a, const triangle_t<T>  &_b, vec3_t<T> _axis)
    {
        axis_proj_t<T>  a = axis_proj_t<T> ::interval(_a, _axis);
        axis_proj_t<T>  b = axis_proj_t<T> ::interval(_b, _axis);
        return islessequal(b.min, a.max) && islessequal(a.min, b.max);
    }//()


    template<typename T> constexpr  bool intersection(const triangle_t<T>  &_a, const triangle_t<T>  &_b)
    {
        vec3_t<T> axis[] = {
                cross_sat(_a.a, _a.b, _a.b, _a.c),
                cross_sat(_b.a, _b.b, _b.b, _b.c),

                cross_sat(_b.a, _b.b, _a.a, _a.b),
                cross_sat(_b.a, _b.b, _a.b, _a.c),
                cross_sat(_b.a, _b.b, _a.c, _a.a),

                cross_sat(_b.b, _b.c, _a.a, _a.b),
                cross_sat(_b.b, _b.c, _a.b, _a.c),
                cross_sat(_b.b, _b.c, _a.c, _a.a),

                cross_sat(_b.c, _b.a, _a.a, _a.b),
                cross_sat(_b.c, _b.a, _a.b, _a.c),
                cross_sat(_b.c, _b.a, _a.c, _a.a)
        };///<

        for (uint32_t i = 0; i < 11; ++i) {
            if (!proj_overlap(_a, _b, axis[i]))
                return false;
        }//-

        return true;
    }//()




//======================================================================================================================
//----TRIANGLE and LINE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const triangle_t<T>  &_triangle, const line_t<T> &_line)
    {
        ray_t<T>  r{_line.p0, normalize(_line.p1 - _line.p0)};
        T t = intersection(r, _triangle);

        return isgreaterequal(t, T(0)) && islessequal(t * t, length_sq(_line));
    }//()

    template<typename T> constexpr  bool intersection(const line_t<T> &_line, const triangle_t<T>  &_triangle)
    {
        return intersection(_triangle, _line);
    }//()




//======================================================================================================================
//----FRUSTUM and POINT
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const frustum_t<T>  &_frustum, vec3_t<T> _point)
    {
        for(uint32_t i = 0; i < 6; ++i){
            if(classify(_frustum.planes[i], _point) < 0)
                return false;
        }//-
        return true;
    }//()

    template<typename T> constexpr  bool intersection(vec3_t<T> _point, const frustum_t<T>  &_frustum)
    {
        return intersection(_frustum, _point);
    }//()




//======================================================================================================================
//----FRUSTUM and LINE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const frustum_t<T>  &_frustum, const line_t<T> &_line)
    {
        for(uint32_t i = 0; i < 6; ++i){
            if(classify(_frustum.planes[i], _line) < 0)
                return false;
        }//-
        return true;
    }//()

    template<typename T> constexpr  bool intersection(const line_t<T> &_line, const frustum_t<T>  &_frustum)
    {
        return intersection(_frustum, _line);
    }//()




//======================================================================================================================
//----FRUSTUM and SPHERE
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const frustum_t<T>  &_frustum, const sphere_t<T>  &_sphere)
    {
        for(uint32_t i = 0; i < 6; ++i){
            if(isless(plane_t<T>::test_point(_frustum.planes[i], _sphere.position), -_sphere.radius))
                return false;
        }//-
        return true;
    }//()

    template<typename T> constexpr  bool intersection(const sphere_t<T>  &_sphere, const frustum_t<T>  &_frustum)
    {
        return intersection(_frustum, _sphere);
    }//()




//======================================================================================================================
//----FRUSTUM and AABB
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const frustum_t<T>  &_frustum, const aabb_t<T>  &_aabb)
    {
        for(uint32_t i = 0; i < 6; ++i){
            if(isless(classify(_frustum.planes[i], _aabb), T(0)))
                return false;
        }//-
        return true;
    }//()

    template<typename T> constexpr  bool intersection(const aabb_t<T>  &_aabb, const frustum_t<T>  &_frustum)
    {
        return intersection(_frustum, _aabb);
    }//()




//======================================================================================================================
//----FRUSTUM and OBB
//======================================================================================================================

    template<typename T> constexpr  bool intersection(const frustum_t<T>  &_frustum, const obb_t<T>  &_obb)
    {
        for(uint32_t i = 0; i < 6; ++i){
            if(isless(classify(_frustum.planes[i], _obb), T(0)))
                return false;
        }//-
        return true;
    }//()

    template<typename T> constexpr  bool intersection(const obb_t<T>  &_obb, const frustum_t<T>  &_frustum)
    {
        return intersection(_frustum, _obb);
    }//()




}//{}



#endif //EDERA_MATH_INTERSECTIONS_3D_H
