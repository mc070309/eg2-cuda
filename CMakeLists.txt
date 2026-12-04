cmake_minimum_required(VERSION 3.24)

# Target RTX 5060 Laptop (Blackwell sm_120) BEFORE project() so CMake does not default to sm_75
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
endif()

project(eg2_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(eg2_core STATIC
    src/runtime/arena.cu
    src/runtime/stream_pool.cu
    src/runtime/ping_pong.cu
    src/ops/fp8.cu
    src/ops/gemm.cu
    src/ops/norm_act.cu
    src/ops/attention.cu
    src/planner/input_planner.cpp
    src/frontend/text_embedder.cu
    src/frontend/vision_tower.cu
    src/frontend/audio_tower.cu
    src/backbone/backbone.cu
    src/engine.cu
    src/loader/gguf.cpp
    src/loader/model_loader.cu
)

target_include_directories(eg2_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
set_target_properties(eg2_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_link_libraries(eg2_core
    PUBLIC
        CUDA::cudart
        CUDA::cublasLt
)

target_compile_options(eg2_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)

if(MSVC)
    target_compile_options(eg2_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /utf-8>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(test_frontend_skeleton
    tests/test_frontend_skeleton.cu
)

target_link_libraries(test_frontend_skeleton PRIVATE eg2_core)
target_compile_options(test_frontend_skeleton PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(test_frontend_skeleton PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(test_vision_tower
    tests/test_vision_tower.cu
)

target_link_libraries(test_vision_tower PRIVATE eg2_core)
target_compile_options(test_vision_tower PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(test_vision_tower PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(test_audio_tower
    tests/test_audio_tower.cu
)

target_link_libraries(test_audio_tower PRIVATE eg2_core)
target_compile_options(test_audio_tower PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(test_audio_tower PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(test_backbone
    tests/test_backbone.cu
)

target_link_libraries(test_backbone PRIVATE eg2_core)
target_compile_options(test_backbone PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(test_backbone PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(test_e2e_engine
    tests/test_e2e_engine.cu
)

target_link_libraries(test_e2e_engine PRIVATE eg2_core)
target_compile_options(test_e2e_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(test_e2e_engine PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(test_fp8_backbone
    tests/test_fp8_backbone.cu
)

target_link_libraries(test_fp8_backbone PRIVATE eg2_core)
target_compile_options(test_fp8_backbone PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(test_fp8_backbone PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(test_full_fp8_stack
    tests/test_full_fp8_stack.cu
)

target_link_libraries(test_full_fp8_stack PRIVATE eg2_core)
target_compile_options(test_full_fp8_stack PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(test_full_fp8_stack PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(test_gguf_parity
    tests/test_gguf_parity.cu
)

target_link_libraries(test_gguf_parity PRIVATE eg2_core)
target_compile_options(test_gguf_parity PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(test_gguf_parity PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

add_executable(bench_e2e_gguf
    tests/bench_e2e_gguf.cu
)

target_link_libraries(bench_e2e_gguf PRIVATE eg2_core)
target_compile_options(bench_e2e_gguf PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -lineinfo>
)
if(MSVC)
    target_compile_options(bench_e2e_gguf PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
endif()

# Shared C ABI library for Python (ctypes) / C / Rust / Go bindings
add_library(eg2_cuda SHARED
    src/c_api.cpp
)
target_link_libraries(eg2_cuda PRIVATE eg2_core)
target_compile_definitions(eg2_cuda PRIVATE EG2_CUDA_BUILD_SHARED)
if(MSVC)
    target_compile_options(eg2_cuda PRIVATE /W4 /O2 /utf-8)
endif()
