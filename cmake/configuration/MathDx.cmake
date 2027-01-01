# Optional Volterra FFT headers and the cuFFTDx architecture descriptor.
set(
    AI_FACTORY_MATHDX_ROOT "" CACHE PATH
    "Root of NVIDIA mathDx (enables cuFFTDx Volterra pricers)"
)

if(AI_FACTORY_MATHDX_ROOT)
    if(NOT EXISTS "${AI_FACTORY_MATHDX_ROOT}/include/cufftdx.hpp")
        message(FATAL_ERROR
            "AI_FACTORY_MATHDX_ROOT does not contain include/cufftdx.hpp"
        )
    endif()
    set(_ai_factory_cufftdx_version_header
        "${AI_FACTORY_MATHDX_ROOT}/include/cufftdx/cufftdx_version.hpp")
    if(NOT EXISTS "${_ai_factory_cufftdx_version_header}")
        message(FATAL_ERROR "mathDx is missing the cuFFTDx version header")
    endif()
    file(STRINGS "${_ai_factory_cufftdx_version_header}"
        _ai_factory_cufftdx_version_line
        REGEX "^#define CUFFTDX_VERSION [0-9]+$")
    if(NOT _ai_factory_cufftdx_version_line STREQUAL
        "#define CUFFTDX_VERSION 10601")
        message(FATAL_ERROR
            "FFT targets require cuFFTDx 1.6.1 from mathDx 25.12.1 "
            "CUDA 12; found '${_ai_factory_cufftdx_version_line}'")
    endif()
    # cuFFTDx 1.6.1 (mathDx 25.12.1 CUDA 12) supports Volta SM70 and the
    # architectures below. A mono-architecture build uses its exact
    # descriptor. A fatbin uses the oldest requested descriptor as a portable
    # implementation profile while nvcc still emits code for every requested
    # architecture. Per-GPU tuning belongs to a separate mono-architecture
    # build and performance baseline.
    set(_ai_factory_cufftdx_supported_architectures
        70 75 80 86 87 89 90 100 101 103 120 121
    )
    set(_ai_factory_cufftdx_requested_architectures)
    foreach(architecture IN LISTS CUDA_WORKBENCH_ARCHITECTURES)
        if(NOT architecture MATCHES "^([0-9]+)(-real|-virtual)?$")
            message(FATAL_ERROR
                "Unsupported CUDA architecture spelling '${architecture}' "
                "for cuFFTDx; use a numeric CMake architecture"
            )
        endif()
        set(architecture_number "${CMAKE_MATCH_1}")
        if(NOT architecture_number IN_LIST
            _ai_factory_cufftdx_supported_architectures)
            message(FATAL_ERROR
                "cuFFTDx 1.6.1 does not expose an SM descriptor for "
                "architecture ${architecture_number}; supported project "
                "descriptors are ${_ai_factory_cufftdx_supported_architectures}"
            )
        endif()
        list(APPEND _ai_factory_cufftdx_requested_architectures
            "${architecture_number}"
        )
    endforeach()
    list(REMOVE_DUPLICATES _ai_factory_cufftdx_requested_architectures)
    list(SORT _ai_factory_cufftdx_requested_architectures
        COMPARE NATURAL ORDER ASCENDING
    )
    list(GET _ai_factory_cufftdx_requested_architectures 0
        _ai_factory_cufftdx_profile_architecture
    )
    math(EXPR _ai_factory_cufftdx_descriptor
        "${_ai_factory_cufftdx_profile_architecture} * 10"
    )
    add_library(ai_factory_cufftdx INTERFACE)
    target_include_directories(
        ai_factory_cufftdx SYSTEM INTERFACE
        ${AI_FACTORY_MATHDX_ROOT}/include
        ${AI_FACTORY_MATHDX_ROOT}/external/cutlass/include
    )
    target_compile_definitions(
        ai_factory_cufftdx INTERFACE
        AI_FACTORY_HAS_CUFFTDX=1
        AI_FACTORY_CUFFTDX_ARCHITECTURE=${_ai_factory_cufftdx_descriptor}
    )
    list(LENGTH _ai_factory_cufftdx_requested_architectures
        _ai_factory_cufftdx_architecture_count
    )
    if(_ai_factory_cufftdx_architecture_count GREATER 1)
        message(STATUS
            "cuFFTDx fatbin architectures "
            "${_ai_factory_cufftdx_requested_architectures}; using portable "
            "SM${_ai_factory_cufftdx_profile_architecture} FFT profile"
        )
    else()
        message(STATUS
            "cuFFTDx mono-architecture profile: "
            "SM${_ai_factory_cufftdx_profile_architecture}"
        )
    endif()
    # Header-only causal Volterra compositions. Callers can instantiate a new
    # path/product pair in their own CUDA unit while reusing this FFT profile.
    add_library(ai_factory_causal_fft INTERFACE)
    target_include_directories(ai_factory_causal_fft INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(ai_factory_causal_fft INTERFACE ai_factory_cufftdx)
    target_compile_features(ai_factory_causal_fft INTERFACE cxx_std_20)
endif()
