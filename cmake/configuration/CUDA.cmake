# Compiler dialect, toolkit versions and the architecture used for device code.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if((CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.9
        OR NOT CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
    AND (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.2
        OR NOT CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.3))
    message(FATAL_ERROR "AI_factory requires CUDA Toolkit 12.9.x or 13.2.x")
endif()

# CMake has recognized CUDA_STANDARD 20 since 3.20, but older releases do not
# always provide NVIDIA's dialect flag. CUDA 12.9 accepts this flag directly.
if(NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION)
    set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "--std=c++20")
    set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "--std=c++20")
endif()

option(
    AI_FACTORY_USE_CCACHE
    "Use ccache for repeated C++ and CUDA compilations when available"
    ON
)
if(AI_FACTORY_USE_CCACHE)
    find_program(AI_FACTORY_CCACHE_PROGRAM ccache)
    if(AI_FACTORY_CCACHE_PROGRAM)
        set(CMAKE_CXX_COMPILER_LAUNCHER "${AI_FACTORY_CCACHE_PROGRAM}")
        set(CMAKE_CUDA_COMPILER_LAUNCHER "${AI_FACTORY_CCACHE_PROGRAM}")
        message(STATUS "Compiler cache: ${AI_FACTORY_CCACHE_PROGRAM}")
    else()
        message(STATUS "Compiler cache: ccache not found (optional)")
    endif()
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Keep the historical V100 default on CUDA 12.9. Allow the standard CMake
# architecture option on fresh builds as well as the existing project presets.
if(NOT _ai_factory_requested_architectures)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13)
        set(_ai_factory_requested_architectures 70)
    else()
        set(_ai_factory_requested_architectures "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
endif()
set(
    CUDA_WORKBENCH_ARCHITECTURES "${_ai_factory_requested_architectures}"
    CACHE STRING
    "CUDA architectures (for example 70, 86, or 70;86)"
)
# Keep the cache and the actual target flags in sync. CMake may cache the
# compiler's probed default architecture before this project selects its SM.
set(CMAKE_CUDA_ARCHITECTURES "${CUDA_WORKBENCH_ARCHITECTURES}" CACHE STRING
    "CUDA architectures selected for this AI_factory build" FORCE)
