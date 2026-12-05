#=======================================================================================================================
#----[DEEP LEARNING BENCHMARKS]-------------------------------------------------------------[DEEP LEARNING BENCHMARKS]
#=======================================================================================================================
add_executable(eml_dl_bench dl_bench.cpp)
target_link_libraries(eml_dl_bench PRIVATE eml::dl)
target_compile_options(eml_dl_bench PRIVATE -Wall -Wextra -O2)
add_sycl_to_target(TARGET eml_dl_bench SOURCES dl_bench.cpp)
