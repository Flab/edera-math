//
// instantiates the whole API with double: the templates are checked by the compiler only when they are used,
// so this file finds the functions that do not compile (as many did, with float and double)
//

#include "test_utils.h"

namespace {

    template<typename T>
    void use_everything()
    {
        using namespace eml;

        vec2_t<T> a2{1, 2}, b2{3, 4};
        vec3_t<T> a{1, 2, 3}, b{4, 5, 6}, c{0, 1, 0};
        vec4_t<T> a4{1, 2, 3, 4}, b4{4, 3, 2, 1};

        //----vec
        (void)abs(a2); (void)abs(a); (void)abs(a4);
        (void)compare(a, b); (void)isequal(a2, b2); (void)isequal(a4, b4);
        (void)almost_equal(a2, b2); (void)almost_equal(a, b); (void)almost_equal(a4, b4);
        (void)dot(a2, b2); (void)dot(a4, b4); (void)cross(a, b);
        (void)length(a2); (void)length(a4); (void)length_sq(a2); (void)length_sq(a4);
        (void)distance(a2, b2); (void)distance(a4, b4); (void)distance_sq(a, b);
        (void)normalize(a2); (void)normalize(a); (void)normalize(a4);
        (void)triple_product(a, b, c); (void)triple_product(a4, b4, a4);
        (void)cross_sat(a, b); (void)cross_sat(a, b, c, a);
        (void)angle_between_rad(a2, b2); (void)angle_between_deg(a, b); (void)angle_between_deg(a4, b4);
        (void)projection(a2, b2); (void)projection(a, b); (void)projection(a4, b4);
        (void)perpendicular(a2, b2); (void)perpendicular(a, b); (void)perpendicular(a4, b4);
        (void)reflection(a2, b2); (void)reflection(a, b); (void)reflection(a4, b4);
        (void)centroid(&a2, 1); (void)centroid(&a, 1); (void)centroid(&a4, 1);
        vec2_t<T> mn2, mx2; vec3_t<T> mn, mx;
        extreme_points(&a2, 1, mn2, mx2); extreme_points(&a, 1, mn, mx);
        T packed[] = {1, 2, 3, 4, 5, 6};
        extreme_points(packed, 6, mn, mx);
        extreme_points_along_direction(&a2, 1, b2, mn2, mx2);
        extreme_points_along_direction(&a, 1, b, mn, mx);
        (void)spherical_coordinates_deg(T(1), T(2), T(3));

        //----quat
        quat_t<T> q = rotation_quat_x_deg(T(10)), r = rotation_quat_y_rad(T(1));
        (void)(q + r); (void)(q - r); (void)(-q); (void)(q * r); (void)(q / r); (void)(q * T(2)); (void)(T(2) * q); (void)(q / T(2));
        q += r; q -= r; q *= r; q /= r; q *= T(1); q /= T(1);
        (void)(q * a); (void)(q == r); (void)(q != r); (void)same_rotation(q, r);
        (void)dot(q, r); (void)length(q); (void)length_sq(q); (void)distance(q, r); (void)distance_sq(q, r);
        (void)normalize(q); (void)conjugate(q); (void)inverse(q);
        (void)quaternion_from_axis_deg(a, T(10)); (void)quaternion_from_euler_deg(T(1), T(2), T(3));
        (void)quaternion_from_angle_between(a, b); (void)get_axis(q); (void)get_angle(q);
        (void)to_euler(q); (void)to_mat4(q); (void)to_vec_side(q); (void)to_vec_up(q); (void)to_vec_forward(q);
        (void)rotation_quat_z_deg(T(1)); (void)rotation_quat_deg(a, T(1)); (void)rotation_quat_rad(a, T(1));

        //----mat
        mat2_t<T> m2 = mat2_identity<T>();
        mat3_t<T> m3 = mat3_identity<T>();
        mat4_t<T> m4 = mat4_identity<T>();
        (void)(m2 + m2); (void)(m2 - m2); (void)(m2 * m2); (void)(m2 * T(2)); (void)(m2 / T(2)); (void)(m2 / m2); (void)(m2 * a2);
        m2 += m2; m2 -= m2; m2 *= m2; m2 *= T(1); m2 /= T(1); m2 /= mat2_identity<T>();
        (void)(m3 + m3); (void)(m3 - m3); (void)(m3 * m3); (void)(m3 * T(2)); (void)(m3 * a);
        (void)(m4 + m4); (void)(m4 - m4); (void)(m4 * m4); (void)(m4 * T(2)); (void)(m4 / T(2)); (void)(m4 / m4);
        (void)(m4 * a4); (void)(m4 * a);
        m4 += m4; m4 -= m4; m4 *= m4; m4 *= T(1); m4 /= T(1); m4 /= mat4_identity<T>();
        (void)(m2 == m2); (void)(m2 != m2); (void)(m3 == m3); (void)(m3 != m3); (void)(m4 == m4); (void)(m4 != m4);
        (void)almost_equal(m2, m2); (void)almost_equal(m3, m3); (void)almost_equal(m4, m4);
        (void)transpose(m2); (void)transpose(m3); (void)transpose(m4);
        (void)determinant(m2); (void)determinant(m3); (void)determinant(m4);
        (void)inverse(m2); (void)inverse(m4); (void)trace(m2); (void)trace(m3); (void)trace(m4);
        (void)translation(a); (void)scale(a); (void)mat2d_rotation_deg(T(1));
        (void)mat_rotation_x_deg(T(1)); (void)mat_rotation_y_deg(T(1)); (void)mat_rotation_z_deg(T(1)); (void)mat_rotation_deg(a, T(1));
        (void)mat_yaw_pitch_roll_deg(T(1), T(2), T(3)); (void)mat_lookat(a, b, c);
        (void)ortho(T(-1), T(1), T(-1), T(1)); (void)ortho(T(-1), T(1), T(-1), T(1), T(1), T(10));
        (void)perspective(T(60), T(1), T(1), T(10)); (void)projection(T(1), T(1), T(1), T(10));
        (void)unproject(m4, m4, vec4_t<T>{0, 0, 1, 1}, a);
        quat_t<T> rq; vec3_t<T> tt, ss, sk;
        mat_compose(m4, q, a, b); mat_decompose(m4, rq, tt, ss, sk); mat_decompose(to_ptr(m4), rq, tt, ss, sk);
        (void)mat_covariance(&a, 1); (void)mat_cramer_solver(m3, a); (void)mat_eigen_vector(&a, 1, 5);
        mat3_t<T> ev; mat_jacobi(m3, ev, 5);

        //----dual quaternion and transform
        dual_quat_t<T> dq = rot_disp_to_dual_quat(q, a);
        (void)(dq + dq); (void)(dq - dq); (void)(dq * dq); (void)(dq * T(2)); (void)(dq * a);
        dq += dq; dq -= dq; dq *= dq; dq *= T(1);
        (void)conjugate(dq); (void)normalize(dq); (void)to_mat4(dq); (void)get_rotation(dq); (void)get_displacement(dq);

        transform_t<T> tr{q, a, b};
        (void)to_mat4(tr); (void)to_dual_quat(tr); (void)inverse(tr); (void)combine(tr, tr);
        (void)transform_point(tr, a); (void)transform_vector(tr, a); (void)almost_equal(tr, tr);
        (void)transform_from_mat4(m4); (void)transform_from_mat4(to_ptr(m4)); (void)transform_from_dual_quaternion(dq);

        //----shapes
        points_t<T, 4> pts; (void)pts.data();
        line_t<T> l{a, b}; line2d_t<T> l2{a2, b2};
        (void)length(l); (void)length_sq(l2); (void)(l == l); (void)(l2 != l2);
        ray_t<T> ry = ray_t<T>::create(a, b);
        (void)ray_t<T>::end_point(ry, T(1));
        (void)ray_t<T>::create_from_view(m4, m4, a, a2, b2);
        (void)ray_t<T>::create_from_unproject_point(m4, m4, a2, b2, a2);
        plane_t<T> pl = plane_t<T>::create(a, b, c);
        (void)plane_t<T>::test_point(pl, a); (void)plane_t<T>::overlap(pl, pl, pl);
        sphere_t<T> sp{a, T(1)};
        sphere_t<T>::grow(sp, b); (void)sphere_t<T>::grown(sp, b); (void)sphere_t<T>::create(a, b);
        (void)sphere_t<T>::create_from_eigen_vector(&a, 1, 5);
        triangle_t<T> tri{a, b, c}; triangle2d_t<T> tri2{a2, b2, a2};
        (void)barycentric_coordinates(tri, a); (void)barycentric_coordinates(tri2, a2);
        aabb_t<T> bx = aabb_t<T>::create(a, b);
        (void)aabb_t<T>::create(&a, 1); (void)aabb_t<T>::create(packed, 6); (void)aabb_t<T>::get_vertices(bx);
        (void)(bx == bx); (void)(bx != bx);
        obb_t<T> ob = obb_t<T>::create(bx, q);
        (void)(ob == ob); (void)(ob != ob);
        pivot_t<T> pv; pivot2d_t<T> pv2; (void)(pv == pv); (void)(pv2 != pv2);
        ap_axis_t<T> ap{T(1), T(2), T(3)}; (void)ap;
        (void)axis_proj_t<T>::interval(bx, a); (void)axis_proj_t<T>::interval(ob, a); (void)axis_proj_t<T>::interval(tri, a);
        frustum_t<T> fr = frustum_t<T>::create(m4);
        (void)fr.get_points(); (void)fr.top(); (void)fr.bottom(); (void)fr.left(); (void)fr.right(); (void)fr.near(); (void)fr.far();

        //----2d shapes
        circle2d_t<T> ci{a2, T(1)};
        (void)circle2d_t<T>::bound(&a2, 1); (void)circle2d_t<T>::bound(packed, 6);
        rectangle2d_t<T> re = rectangle2d_t<T>::create(a2, b2);
        (void)rectangle2d_t<T>::bound(&a2, 1); (void)rectangle2d_t<T>::bound(packed, 6);
        oriented_rectangle2d_t<T> ore{a2, b2, T(30)};
        (void)axis_proj2d_t<T>::interval(re, a2); (void)axis_proj2d_t<T>::interval(ore, a2);
        rectangle_t<T> re3 = rectangle_t<T>::create(a, b);
        (void)rectangle_t<T>::bound(&a, 1); (void)rectangle_t<T>::bound(packed, 6); (void)re3;

        //----intersections 2d
        (void)intersection(a2, l2); (void)intersection(l2, a2);
        (void)intersection(a2, re); (void)intersection(re, a2); (void)intersection(a2, ore); (void)intersection(ore, a2);
        (void)intersection(a2, ci); (void)intersection(ci, a2);
        (void)intersection(l2, ci); (void)intersection(ci, l2); (void)intersection(l2, re); (void)intersection(re, l2);
        (void)intersection(l2, ore); (void)intersection(ore, l2);
        (void)intersection(ci, ci); (void)intersection(ci, re); (void)intersection(re, ci); (void)intersection(ci, ore); (void)intersection(ore, ci);
        (void)intersection(re, re); (void)intersection(re, ore); (void)intersection(ore, re); (void)intersection(ore, ore);
        (void)intersection_sat(re, re); (void)intersection_sat(re, ore);

        //----intersections 3d
        (void)hit(ry, sp); (void)hit(ry, bx); (void)hit(ry, ob); (void)hit(ry, pl); (void)hit(ry, tri);
        (void)intersection(ry, a); (void)closest(ry, a);
        (void)intersection(tri, a); (void)intersection(a, tri); (void)closest(a, tri); (void)closest(tri, a);
        (void)intersection(l, a); (void)intersection(a, l); (void)closest(a, l); (void)closest(l, a);
        (void)intersection(a, sp); (void)intersection(sp, a); (void)closest(a, sp); (void)closest(sp, a);
        (void)intersection(a, bx); (void)intersection(bx, a); (void)closest(a, bx); (void)closest(bx, a);
        (void)intersection(a, ob); (void)intersection(ob, a); (void)closest(a, ob); (void)closest(ob, a);
        (void)intersection(a, pl); (void)intersection(pl, a); (void)closest(a, pl); (void)closest(pl, a);
        (void)classify(pl, a); (void)classify(a, pl);
        (void)intersection(l, sp); (void)intersection(sp, l); (void)intersection(l, bx); (void)intersection(bx, l);
        (void)intersection(l, ob); (void)intersection(ob, l); (void)intersection(l, pl); (void)intersection(pl, l);
        (void)classify(pl, l); (void)classify(l, pl);
        (void)intersection(sp, sp); (void)intersection(sp, bx); (void)intersection(bx, sp); (void)intersection(sp, ob); (void)intersection(ob, sp);
        (void)intersection(sp, pl); (void)intersection(pl, sp);
        (void)intersection(bx, bx); (void)is_inside(bx, bx); (void)intersection(bx, ob); (void)intersection(ob, bx);
        (void)intersection(bx, pl); (void)intersection(pl, bx); (void)intersection(ob, ob); (void)intersection(pl, pl);
        (void)classify(pl, bx); (void)classify(bx, pl); (void)classify(pl, ob); (void)classify(ob, pl);
        (void)intersection(tri, sp); (void)intersection(sp, tri); (void)intersection(tri, bx); (void)intersection(bx, tri);
        (void)intersection(tri, ob); (void)intersection(ob, tri); (void)intersection(tri, pl); (void)intersection(pl, tri);
        (void)intersection(tri, tri); (void)intersection(tri, l); (void)intersection(l, tri);
        (void)intersection(fr, a); (void)intersection(a, fr); (void)intersection(fr, l); (void)intersection(l, fr);
        (void)intersection(fr, sp); (void)intersection(sp, fr); (void)intersection(fr, bx); (void)intersection(bx, fr);
        (void)intersection(fr, ob); (void)intersection(ob, fr);

        //----curves and interpolation
        (void)bezier_quadratic_scalar(T(0), T(1), T(2), T(0.5)); (void)bezier_quadratic(a, b, c, T(0.5));
        (void)bezier_cubic(T(0), T(1), T(2), T(3), T(0.5)); (void)bezier_cubic(a, b, c, a, T(0.5));
        (void)hermite_cubic_scalar(T(0), T(1), T(2), T(3), T(0.5)); (void)hermite_cubic(a, b, c, a, T(0.5));
        (void)hermite_cubic(q, q, q, q, T(0.5)); (void)catmull_rom(a, b, c, a, T(0.5));
        (void)smoothstep(T(0), T(1), T(0.5)); (void)smoothstep_perlin(T(0), T(1), T(0.5));
        (void)smoothstep(a2, b2, T(0.5)); (void)smoothstep(a, b, T(0.5));

        //----rn and stat
        vecn_t<T, 3> vn{packed, 3};
        (void)isequal(vn, vn); (void)dot(vn, vn); (void)length(vn); (void)length_sq(vn);
        (void)distance(vn, vn); (void)distance_sq(vn, vn); (void)normalized(vn); normalize(vn);
        matn_t<T, 2, 2> mn_; (void)mn_[0];
        (void)average(packed, 6); (void)variance(packed, 6);
    }//()

}//{}


TEST(api, compiles_with_float_and_double)
{
    use_everything<float>();
    use_everything<double>();
    SUCCEED();
}//()
