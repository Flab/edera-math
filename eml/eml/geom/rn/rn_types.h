//
// Created by Fabio Gagliardi on 2/27/2017.
//

#ifndef EDERA_MATH_RN_TYPES_H
#define EDERA_MATH_RN_TYPES_H

#include "eml/config.h"



namespace eml{



//======================================================================================================================
//----N SIZE VECTOR
//=====================================================================================================================

    template<typename T, size_t N>
    class vecn_t
    {
    public:
        constexpr vecn_t()
            :m_array{}
        {}//()

        // copies the first n values of _v (n <= N), the others are zero
        constexpr vecn_t(const T *_v, size_t n)
            :m_array{}
        {
            EML_ASSERT(n <= N, "vecn_t: too many values");
            for(size_t i = 0; i < n; ++i)
                m_array[i] = _v[i];
        }//()


        constexpr explicit vecn_t(const T (&_v)[N])
            :m_array{}
        {
            *this = _v;
        }//()


        constexpr vecn_t(const vecn_t &_v)
            :m_array{}
        {
            *this = _v;
        }//()

        constexpr vecn_t& operator =(const vecn_t &_v)
        {
            for(size_t i = 0; i < N; ++i)
                m_array[i] = _v.m_array[i];
            return *this;
        }//()


        constexpr vecn_t& operator =(const T (&_v)[N])
        {
            for(size_t i = 0; i < N; ++i)
                m_array[i] = _v[i];
            return *this;
        }//()



        constexpr const T& operator[](size_t i)const
        {
            return m_array[i];
        }//()
        constexpr T& operator[](size_t i)
        {
            return m_array[i];
        }//()


        constexpr const T* operator *()const
        {
            return &m_array[0];
        }//()


        static constexpr size_t size() { return N; }

    private:
        T m_array[N];
    };//[]





//======================================================================================================================
//----C columns x R rows MATRIX  (column-major: m[c][r] is the element at column c, row r)
//=====================================================================================================================

    template<typename T, size_t C, size_t R>
    class matn_t
    {
    public:
        constexpr matn_t()
            :m_array{}
        {}//()

        constexpr explicit matn_t(const T (&_m)[C * R])
            :m_array{}
        {
            *this = _m;
        }//()

        constexpr matn_t(const matn_t &_m)
            :m_array{}
        {
            *this = _m;
        }//()



        constexpr matn_t& operator =(const matn_t &_m)
        {
            for(size_t i = 0; i < C * R; ++i)
                m_array[i] = _m.m_array[i];
            return *this;
        }//()

        constexpr matn_t& operator =(const T (&_m)[C * R])
        {
            for(size_t i = 0; i < C * R; ++i)
                m_array[i] = _m[i];
            return *this;
        }//()


        // the column c (R values)
        constexpr const T* operator[](size_t c)const
        {
            return &(m_array[c * R]);
        }//()
        constexpr T* operator[](size_t c)
        {
            return &(m_array[c * R]);
        }//()


        constexpr const T* operator *()const
        {
            return &m_array[0];
        }//()

        static constexpr size_t columns() { return C; }
        static constexpr size_t rows()    { return R; }

    private:
        T m_array[C * R];
    };//[]

}//{}

#endif //EDERA_MATH_RN_TYPES_H
