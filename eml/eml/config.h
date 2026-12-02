//
// Created by Fabio Gagliardi on 2/26/2017.
//

#ifndef EDERA_MATH_CONFIG_H
#define EDERA_MATH_CONFIG_H

#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <cinttypes>
#include <memory>


#if !defined(__clang__)
#error "eml requires Clang/LLVM: it uses ext_vector_type and diagnose_if"
#endif


#define  EML_INLINE inline __attribute__((always_inline))
#define  EML_STATIC_INLINE static inline __attribute__((always_inline))


//----[assert] aborts with a message when the condition is false
#ifndef EML_ASSERT
#define EML_ASSERT(cond, message)                                                   \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "eml: %s (%s:%d)\n", message, __FILE__, __LINE__); \
            std::abort();                                                           \
        }                                                                           \
    } while (0)
#endif


#ifndef EML_WARNING_IF
#define EML_WARNING_IF(expression, message)   __attribute__((diagnose_if(expression, message,"warning")))
#endif


namespace eml{


}//{}

#endif //EDERA_MATH_CONFIG_H
