# Build shared pricing units, catalogue generators and optional tests.
cmake_minimum_required(VERSION 3.20)
set(_ai_factory_requested_architectures "${CMAKE_CUDA_ARCHITECTURES}")
project(ai_factory_cuda_workbench LANGUAGES CXX CUDA)
include(cmake/configuration/CUDA.cmake)
include(CTest)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(nlohmann_json 3.2.0 REQUIRED)

option(
    AI_FACTORY_ENABLE_LOCAL_EXPERIMENTS
    "Include disposable targets declared by work/experiments/CMakeLists.txt"
    OFF
)

# Domain modules own target registration; this root only configures and
# orchestrates. Taking the configured target inventory before and after each
# include records ownership without maintaining a parallel target list.
macro(ai_factory_include_owned_module module_path)
    get_property(_ai_factory_targets_before DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    include(${module_path})
    get_property(_ai_factory_targets_after DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    set(_ai_factory_new_targets ${_ai_factory_targets_after})
    if(_ai_factory_targets_before)
        list(REMOVE_ITEM _ai_factory_new_targets ${_ai_factory_targets_before})
    endif()
    foreach(_ai_factory_owned_target IN LISTS _ai_factory_new_targets)
        set_property(
            TARGET ${_ai_factory_owned_target}
            PROPERTY AI_FACTORY_OWNER_MODULE ${module_path}
        )
    endforeach()
endmacro()

# CTest creates dashboard targets while processing the root configuration.
get_property(_ai_factory_root_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(_ai_factory_root_target IN LISTS _ai_factory_root_targets)
    set_property(
        TARGET ${_ai_factory_root_target}
        PROPERTY AI_FACTORY_OWNER_MODULE CMakeLists.txt
    )
endforeach()

ai_factory_include_owned_module(cmake/configuration/Tuning.cmake)
ai_factory_include_owned_module(cmake/configuration/MathDx.cmake)
ai_factory_include_owned_module(cmake/libraries/Runtime.cmake)
ai_factory_include_owned_module(cmake/libraries/Pricing.cmake)
ai_factory_include_owned_module(cmake/catalog/MultiAsset.cmake)
option(AI_FACTORY_BUILD_CATALOG "Register dataset generators using Python and PyYAML" ON)
if(AI_FACTORY_BUILD_CATALOG)
    ai_factory_include_owned_module(cmake/catalog/Generators.cmake)
else()
    file(WRITE "${CMAKE_BINARY_DIR}/generators.txt" "")
endif()
if(AI_FACTORY_ENABLE_LOCAL_EXPERIMENTS)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/work/experiments/CMakeLists.txt")
        message(FATAL_ERROR
            "AI_FACTORY_ENABLE_LOCAL_EXPERIMENTS requires "
            "work/experiments/CMakeLists.txt"
        )
    endif()
    set(AI_FACTORY_REGISTERING_LOCAL_EXPERIMENTS ON)
    ai_factory_include_owned_module(work/experiments/CMakeLists.txt)
    unset(AI_FACTORY_REGISTERING_LOCAL_EXPERIMENTS)
endif()
if(BUILD_TESTING)
    ai_factory_include_owned_module(cmake/tests/Host.cmake)
    ai_factory_include_owned_module(cmake/tests/CUDA.cmake)
endif()

option(AI_FACTORY_ENABLE_MAINTAINER "Build local audits and performance studies" OFF)
if(AI_FACTORY_ENABLE_MAINTAINER)
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/maintainer/cmake/AIFactoryPerformance.cmake")
        message(FATAL_ERROR "AI_FACTORY_ENABLE_MAINTAINER requires maintainer/")
    endif()
    ai_factory_include_owned_module(maintainer/cmake/AIFactoryPerformance.cmake)
    if(BUILD_TESTING)
        ai_factory_include_owned_module(maintainer/cmake/AIFactoryDiagnostics.cmake)
        ai_factory_include_owned_module(maintainer/cmake/AIFactoryArchitectureChecks.cmake)
        ai_factory_include_owned_module(maintainer/cmake/AIFactoryPriceGradientStudies.cmake)
        ai_factory_include_owned_module(maintainer/cmake/AIFactoryLearningTests.cmake)
        if(EXISTS "${CMAKE_SOURCE_DIR}/validation")
            ai_factory_include_owned_module(maintainer/cmake/AIFactoryValidation.cmake)
        endif()
    endif()
endif()

get_property(_ai_factory_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(_ai_factory_target IN LISTS _ai_factory_targets)
    get_property(
        _ai_factory_owner_module
        TARGET ${_ai_factory_target}
        PROPERTY AI_FACTORY_OWNER_MODULE
    )
    # A missing internal target must never turn into a silent -lai_factory_*.
    foreach(_links IN ITEMS LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
        get_target_property(_dependencies ${_ai_factory_target} ${_links})
        foreach(_dependency IN LISTS _dependencies)
            if(_dependency MATCHES "^ai_factory_" AND NOT TARGET "${_dependency}")
                message(FATAL_ERROR "${_ai_factory_target} requires missing target ${_dependency}")
            endif()
        endforeach()
    endforeach()
    if(NOT _ai_factory_owner_module)
        message(FATAL_ERROR
            "Target ${_ai_factory_target} has no owning CMake module"
        )
    endif()
endforeach()
