#=======================================================================================================================
#----[DEEP LEARNING EXAMPLES]-----------------------------------------------------------------[DEEP LEARNING EXAMPLES]
#=======================================================================================================================
add_executable(eml_mlp_example mlp.cpp)
target_link_libraries(eml_mlp_example PRIVATE eml::dl)
target_compile_options(eml_mlp_example PRIVATE -Wall -Wextra -O2)
add_sycl_to_target(TARGET eml_mlp_example SOURCES mlp.cpp)
