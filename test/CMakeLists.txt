#=======================================================================================================================
#----[GOOGLE TEST]-------------------------------------------------------------------------------------[GOOGLE TEST]
#=======================================================================================================================
include(FetchContent)

FetchContent_Declare(googletest
        URL      https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
        URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)

set(BUILD_GMOCK   OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# GoogleTest must use the same standard library as eml
eml_use_libcxx(gtest      PRIVATE)
eml_use_libcxx(gtest_main PRIVATE)

include(GoogleTest)



#=======================================================================================================================
#----[TESTS]---------------------------------------------------------------------------------------------------[TESTS]
#=======================================================================================================================
add_executable(eml_tests
        test_utils.h
        common_math_test.cpp
        vec_test.cpp
        quat_test.cpp
        mat_test.cpp
        dual_quat_transform_test.cpp
        shapes_test.cpp
        intersections_2d_test.cpp
        intersections_3d_test.cpp
        curves_test.cpp
        rn_stat_test.cpp
        api_compile_test.cpp
        )

target_link_libraries(eml_tests PRIVATE eml::eml GTest::gtest_main)
# -Wno-psabi: vec3 of double passed by value warns about the AVX ABI, it is only a note
target_compile_options(eml_tests PRIVATE -Wall -Wextra -Wno-psabi)
gtest_discover_tests(eml_tests)



#=======================================================================================================================
#----[DEEP LEARNING TESTS]-------------------------------------------------------------------[DEEP LEARNING TESTS]
#=======================================================================================================================
# every test runs on every device found (CUDA, OpenCL, OpenMP, ...)
if (EML_BUILD_DL)
    set(EML_DL_TEST_SRC
            dl_allocator_test.cpp
            dl_tensor_test.cpp
            dl_ops_test.cpp
            dl_autograd_test.cpp
            dl_nn_test.cpp
            dl_data_test.cpp
            )

    add_executable(eml_dl_tests dl_test_utils.h ${EML_DL_TEST_SRC})
    target_link_libraries(eml_dl_tests PRIVATE eml::dl GTest::gtest_main)
    target_compile_options(eml_dl_tests PRIVATE -Wall -Wextra)
    add_sycl_to_target(TARGET eml_dl_tests SOURCES ${EML_DL_TEST_SRC})

    # PRE_TEST: the list of the tests is read when ctest runs, not at build time (it needs the devices)
    gtest_discover_tests(eml_dl_tests DISCOVERY_MODE PRE_TEST DISCOVERY_TIMEOUT 120)
endif ()
