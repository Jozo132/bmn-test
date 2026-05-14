cmake_minimum_required(VERSION 3.24)

project(bmn_mtc_demo LANGUAGES CXX CUDA)

enable_testing()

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

find_program(POWERSHELL_EXECUTABLE NAMES pwsh powershell)
if(POWERSHELL_EXECUTABLE)
    add_custom_target(
        run_full_deck_probe
        COMMAND ${POWERSHELL_EXECUTABLE} -NoProfile -ExecutionPolicy Bypass -File "${CMAKE_SOURCE_DIR}/scripts/run_full_deck_probe.ps1" -Configuration $<CONFIG> -BuildDir "${CMAKE_BINARY_DIR}" -SkipBuild
        DEPENDS bmn_mtc_demo
        USES_TERMINAL
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        COMMENT "Running automated full-deck probe"
    )
endif()

add_test(
    NAME pickup_order_regression
    COMMAND bmn_mtc_demo --pickup-regression-demo
)