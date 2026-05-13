cmake_minimum_required(VERSION 3.24)

project(bmn_mtc_demo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

add_executable(bmn_mtc_demo
    src/main.cu
)

target_compile_features(bmn_mtc_demo PRIVATE cxx_std_20 cuda_std_20)

set_target_properties(bmn_mtc_demo PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES native
)