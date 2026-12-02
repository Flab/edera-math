#=======================================================================================================================
#----[SOURCES]-----------------------------------------------------------------------------------------------[SOURCES]
#=======================================================================================================================
set(EML_DIR  ${CMAKE_CURRENT_SOURCE_DIR}/eml)


set(EML_GEOM_R4
        ${EML_DIR}/geom/r4/axis.h
        ${EML_DIR}/geom/r4/bounding_boxes.h
        ${EML_DIR}/geom/r4/circle.h
        ${EML_DIR}/geom/r4/curves.h
        ${EML_DIR}/geom/r4/dual_quat.h
        ${EML_DIR}/geom/r4/frustum.h
        ${EML_DIR}/geom/r4/interpolation.h
        ${EML_DIR}/geom/r4/intersections_2d.h
        ${EML_DIR}/geom/r4/intersections_3d.h
        ${EML_DIR}/geom/r4/line.h
        ${EML_DIR}/geom/r4/mat.h
        ${EML_DIR}/geom/r4/pivot.h
        ${EML_DIR}/geom/r4/plane.h
        ${EML_DIR}/geom/r4/points.h
        ${EML_DIR}/geom/r4/quat.h
        ${EML_DIR}/geom/r4/r4_types.h
        ${EML_DIR}/geom/r4/ray.h
        ${EML_DIR}/geom/r4/rectangle.h
        ${EML_DIR}/geom/r4/sphere.h
        ${EML_DIR}/geom/r4/transform.h
        ${EML_DIR}/geom/r4/triangle.h
        ${EML_DIR}/geom/r4/vec.h
        )#----

set(EML_GEOM_RN
        ${EML_DIR}/geom/rn/n_vec.h
        ${EML_DIR}/geom/rn/rn_types.h
        )#----

set(EML_STAT
        ${EML_DIR}/stat/common_stat.h
        )#----

set(EML_INCLUDE
        ${EML_DIR}/common_math.h
        ${EML_DIR}/config.h
        ${EML_DIR}/eml_log.h
        ${EML_DIR}/eml.h
        )#-----

set(EML_SRC
        ${EML_DIR}/eml_log.cpp
        )#-----


add_library(eml STATIC
        ${EML_GEOM_R4}
        ${EML_GEOM_RN}
        ${EML_STAT}
        ${EML_INCLUDE}
        ${EML_SRC}
        )
add_library(eml::eml ALIAS eml)

# the headers are included as <eml/...>
target_include_directories(eml PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(eml PUBLIC cxx_std_17)

if (COMMAND eml_use_libcxx)
    eml_use_libcxx(eml PUBLIC)
endif ()

if (EML_SANITIZERS)
    set(EML_SANITIZER_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
    target_compile_options(eml PUBLIC ${EML_SANITIZER_FLAGS})
    target_link_options   (eml PUBLIC ${EML_SANITIZER_FLAGS})
    message(STATUS "eml: sanitizers ON (address, undefined)")
endif ()



#=======================================================================================================================
#----[DEEP LEARNING]-----------------------------------------------------------------------------------[DEEP LEARNING]
#=======================================================================================================================
# header only: who uses it compiles with AdaptiveCpp, add_sycl_to_target(TARGET <target> SOURCES <files>)
if (EML_BUILD_DL)
    add_library(eml_dl INTERFACE)
    add_library(eml::dl ALIAS eml_dl)
    target_include_directories(eml_dl INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(eml_dl INTERFACE cxx_std_17)
endif ()



#=======================================================================================================================
#----[DOCUMENTATION]-----------------------------------------------------------------------------------[DOCUMENTATION]
#=======================================================================================================================
if (EML_BUILD_DOCS)
    find_package(Doxygen)
    if (DOXYGEN_FOUND)
        set(DOXYGEN_IN  ${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile.in)
        set(DOXYGEN_OUT ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile)

        configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)

        add_custom_target(doc_doxygen ALL
                COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                COMMENT "Generating API documentation with Doxygen"
                VERBATIM)
    else ()
        message(WARNING "eml: Doxygen is needed to build the documentation")
    endif ()
endif ()
