cmake_minimum_required(VERSION 3.21)
project(edera_math VERSION 0.1 LANGUAGES CXX)

#=======================================================================================================================
#----[OPTIONS]-----------------------------------------------------------------------------------------------[OPTIONS]
#=======================================================================================================================
# tests are built only when edera_math is the top-level project
option(EML_BUILD_TESTS  "Build eml unit tests (downloads GoogleTest)"                 ${PROJECT_IS_TOP_LEVEL})
option(EML_USE_LIBCXX   "Use LLVM libc++ as the C++ standard library"                 ON)
option(EML_SANITIZERS   "Build with AddressSanitizer + UndefinedBehaviorSanitizer"    OFF)
option(EML_BUILD_DL     "Build the deep learning part (tensors on SYCL, needs AdaptiveCpp)" OFF)
option(EML_BUILD_EXAMPLES "Build the examples (the deep learning ones need EML_BUILD_DL)"  ${PROJECT_IS_TOP_LEVEL})
option(EML_BUILD_BENCHMARKS "Build the deep learning benchmarks (need EML_BUILD_DL)"  OFF)



#=======================================================================================================================
#----[COMPILER]---------------------------------------------------------------------------------------------[COMPILER]
#=======================================================================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# eml requires Clang (Clang, AppleClang, Emscripten): the code uses ext_vector_type and diagnose_if
if (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "eml requires Clang, found: ${CMAKE_CXX_COMPILER_ID}")
endif ()

message(STATUS "eml: compiler ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")


#----deep learning (SYCL with AdaptiveCpp)
# the AdaptiveCpp runtime is built with libstdc++: the headers pass std types to it,
# so everything in the build (eml, GoogleTest) must use libstdc++
if (EML_BUILD_DL)
    find_package(AdaptiveCpp CONFIG REQUIRED)
    message(STATUS "eml: deep learning ON (AdaptiveCpp ${AdaptiveCpp_VERSION})")
    if (EML_USE_LIBCXX)
        message(STATUS "eml: libc++ OFF because AdaptiveCpp uses libstdc++")
        set(EML_USE_LIBCXX OFF)
    endif ()

    # the containers of the deep learning part: edera (same author), with the same standard library
    include(FetchContent)
    FetchContent_Declare(edera
            GIT_REPOSITORY https://github.com/Flab/edera-containers.git
            GIT_TAG        v0.1)
    set(EDERA_USE_LIBCXX OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(edera)
endif ()


#----libc++
# libc++ is already the default on macOS and Emscripten: only Linux needs the flag
set(EML_LIBCXX_FLAGS "")
if (EML_USE_LIBCXX AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(EML_LIBCXX_FLAGS "-stdlib=libc++")
endif ()

# applies the standard library flags to a target (used also for GoogleTest)
function(eml_use_libcxx target scope)
    if (EML_LIBCXX_FLAGS)
        target_compile_options(${target} ${scope} ${EML_LIBCXX_FLAGS})
        target_link_options   (${target} ${scope} ${EML_LIBCXX_FLAGS})
    endif ()
endfunction()



#=======================================================================================================================
#----[LIBRARY]-----------------------------------------------------------------------------------------------[LIBRARY]
#=======================================================================================================================
add_subdirectory(eml)



#=======================================================================================================================
#----[TESTS]---------------------------------------------------------------------------------------------------[TESTS]
#=======================================================================================================================
if (EML_BUILD_TESTS)
    enable_testing()
    add_subdirectory(test)
endif ()



#=======================================================================================================================
#----[EXAMPLES]---------------------------------------------------------------------------------------------[EXAMPLES]
#=======================================================================================================================
if (EML_BUILD_EXAMPLES AND EML_BUILD_DL)
    add_subdirectory(examples)
endif ()



#=======================================================================================================================
#----[BENCHMARKS]-----------------------------------------------------------------------------------------[BENCHMARKS]
#=======================================================================================================================
if (EML_BUILD_BENCHMARKS AND EML_BUILD_DL)
    add_subdirectory(benchmarks)
endif ()
