cmake_minimum_required(VERSION 3.18)
project(giggle_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(GIGGLE_CUDA_ARCHS "120" CACHE STRING "Semicolon-separated CUDA SM architectures to build (dev default: 120 native)")
option(GIGGLE_CUDA_PTX_LOWEST "Emit PTX for the lowest architecture in GIGGLE_CUDA_ARCHS for forward compatibility" ON)

set(_giggle_lowest_arch "")
set(_giggle_arch_list "")
foreach(_arch IN LISTS GIGGLE_CUDA_ARCHS)
    string(STRIP "${_arch}" _arch_clean)
    if(_arch_clean)
        if(_giggle_lowest_arch STREQUAL "" OR _arch_clean LESS _giggle_lowest_arch)
            set(_giggle_lowest_arch "${_arch_clean}")
        endif()
        list(APPEND _giggle_arch_list "${_arch_clean}-real")
    endif()
endforeach()
if(GIGGLE_CUDA_PTX_LOWEST AND NOT _giggle_lowest_arch STREQUAL "")
    list(APPEND _giggle_arch_list "${_giggle_lowest_arch}-virtual")
endif()
set(CMAKE_CUDA_ARCHITECTURES "${_giggle_arch_list}" CACHE STRING "CUDA architectures derived from GIGGLE_CUDA_ARCHS" FORCE)
message(STATUS "Giggle Engine CUDA architectures (GIGGLE_CUDA_ARCHS=${GIGGLE_CUDA_ARCHS}): ${CMAKE_CUDA_ARCHITECTURES}")

set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -Xcompiler -fPIC")

include_directories(include)

add_library(giggle_engine SHARED
    src/giggle_engine.cu
    kernels/embedding.cu
    kernels/rmsnorm.cu
    kernels/rope.cu
    kernels/swiglu.cu
    kernels/gemv_f16.cu
    kernels/gemv_q5_0.cu
    kernels/gemv_q8_0.cu
    kernels/gemv_q4_k.cu
    kernels/gemv_q6_k.cu
    kernels/quantize_q8_1.cu
    kernels/attention.cu
    kernels/sampling.cu
    kernels/lm_head_argmax.cu
)

set_target_properties(giggle_engine PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

# Optional source-built llama.cpp probe binary for parity/VRAM/benchmark comparisons
set(LLAMACPP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../data/third_party/llama.cpp")
set(LLAMACPP_BIN_DIR "${LLAMACPP_ROOT}/build/bin")
if(EXISTS "${LLAMACPP_ROOT}/include/llama.h" AND EXISTS "${LLAMACPP_BIN_DIR}/libllama.so")
    find_package(CUDAToolkit REQUIRED)
    add_executable(llama_probe bench/llama_probe.cpp)
    target_include_directories(llama_probe PRIVATE
        "${LLAMACPP_ROOT}/include"
        "${LLAMACPP_ROOT}/ggml/include"
    )
    target_link_libraries(llama_probe PRIVATE
        "${LLAMACPP_BIN_DIR}/libllama.so"
        "${LLAMACPP_BIN_DIR}/libggml.so"
        "${LLAMACPP_BIN_DIR}/libggml-base.so"
        CUDA::cudart
        pthread
    )
    set_target_properties(llama_probe PROPERTIES
        BUILD_RPATH "${LLAMACPP_BIN_DIR}"
        INSTALL_RPATH "${LLAMACPP_BIN_DIR}"
    )
endif()
