//
// Created by Fabio Gagliardi on 3/17/2017.
//

#ifndef EDERA_MATH_RAY_H
#define EDERA_MATH_RAY_H

#include "vec.h"
#include "mat.h"

namespace eml{

    // the direction must be normalized
    template <typename T>
    struct ray_t
    {
        vec3_t<T> origin{};
        vec3_t<T> direction{};

        constexpr ray_t()=default;

        constexpr ray_t(vec3_t<T> _o, vec3_t<T> _d)
                :origin   {_o}
                ,direction{_d}
        {}//()

        constexpr ray_t(const ray_t &_r)
                :origin   {_r.origin}
                ,direction{_r.direction}
        {}//()


        constexpr ray_t& operator =(const ray_t &_r){
            origin    = _r.origin;
            direction = _r.direction;
            return *this;
        }//()


        //===============
        //----CREATE
        //===============

        static constexpr ray_t create(vec3_t<T> _from, vec3_t<T> _to)
        {
            return ray_t{_from, normalize(_to - _from)};
        }//()

        // _point: window coordinates (y down), _area: window size, _coords: viewport origin
        static constexpr ray_t create_from_unproject_point(const mat4_t<T> &_prj,
                                                           const mat4_t<T> &_view,
                                                           vec2_t<T> _point,
                                                           vec2_t<T> _area,
                                                           vec2_t<T> _coords)
        {
            vec2_t<T> ap{_point.x, _area.y - _point.y};

            vec4_t<T> rectArea{_coords.x, _coords.y, _area.x, _area.y};
            vec3_t<T> start = unproject(_prj, _view, rectArea, vec3_t<T>{ap.x, ap.y, T(0)});
            vec3_t<T> end   = unproject(_prj, _view, rectArea, vec3_t<T>{ap.x, ap.y, T(1)});

            return ray_t{start, normalize(end - start)};
        }//()

        // _peye: camera position, _pview: window coordinates (y down), _area: window size
        static constexpr ray_t create_from_view(const mat4_t<T> &_prj,
                                                const mat4_t<T> &_view,
                                                vec3_t<T> _peye,
                                                vec2_t<T> _pview,
                                                vec2_t<T> _area)
        {
            T x = ndc_x<T>(_area.x, _pview.x);
            T y = ndc_y<T>(_area.y, _pview.y);

            vec4_t<T> clip{x, y, T(-1), T(1)};
            vec4_t<T> eye = inverse(_prj) * clip;
            eye = vec4_t<T>{eye.x, eye.y, T(-1), T(0)};
            vec4_t<T> dir = inverse(_view) * eye;

            return ray_t<T>{_peye, normalize<T>(dir.xyz)};
        }//()



        //===============
        //----END POINT
        //===============
        static constexpr  vec3_t<T> end_point(const ray_t &_r, T t)
        {
            return _r.origin + (_r.direction * t);
        }//()
    };//[]


}//{}

#endif //EDERA_MATH_RAY_H
