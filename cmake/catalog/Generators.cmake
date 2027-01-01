# Register the executable and exact build dependencies of each dataset.
include(cmake/catalog/NumericalProfiles.cmake)

add_custom_target(parameter_generators)
add_custom_target(price_generators)
add_custom_target(price_gradient_generators)
add_custom_target(sample_generators)

function(ai_factory_collect_generation_dependencies output source)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
    )
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${source}" source_text)
    string(REGEX MATCHALL
        "tools/sampling/parameters/[a-z0-9_]+_generation\\.hpp|(model/equity/(markovian|rough)|model/fixed_income|product)/[a-z0-9_]+/dataset\\.hpp"
        headers "${source_text}")
    set(dependencies)
    foreach(header IN LISTS headers)
        if(header MATCHES "parameters/([a-z0-9_]+)\\.hpp$")
            set(candidate ai_factory_${CMAKE_MATCH_1})
        elseif(header MATCHES "^product/([^/]+)/")
            set(candidate ai_factory_product_${CMAKE_MATCH_1}_dataset)
        elseif(header MATCHES "^model/(equity|fixed_income)/(.*/)?([^/]+)/dataset")
            set(candidate ai_factory_${CMAKE_MATCH_1}_${CMAKE_MATCH_3}_dataset)
        endif()
        if(TARGET ${candidate})
            list(APPEND dependencies ${candidate})
        endif()
    endforeach()
    list(REMOVE_DUPLICATES dependencies)
    set(${output} ${dependencies} PARENT_SCOPE)
endfunction()

function(add_parameter_generator target source)
    add_executable(${target} EXCLUDE_FROM_ALL ${source})
    ai_factory_collect_generation_dependencies(dependencies ${source})
    target_link_libraries(
        ${target} PRIVATE
        ai_factory_parameter_dataset
        ai_factory_dataset_validation
        ${dependencies}
    )
    target_compile_features(${target} PRIVATE cxx_std_20)
    if(NOT AI_FACTORY_REGISTERING_LOCAL_EXPERIMENTS)
        add_dependencies(parameter_generators ${target})
    endif()
endfunction()

# Register one CUDA price generator with shared build settings.
function(add_price_generator target source)
    set(is_gradient FALSE)
    if(ARGV2 STREQUAL "price_gradients" OR
            (ARGC EQUAL 2 AND source MATCHES "(^|/)catalog/(equity|fixed_income)/" AND NOT source MATCHES "/prices/"))
        set(is_gradient TRUE)
    endif()
    if(source MATCHES "(^|/)catalog/equity/rough/" AND
       (is_gradient OR source MATCHES "/(rough_heston|quadratic_rough_heston)/prices/"))
        # Rough preparation and schedule policies include device definitions.
        # Their generated entry points keep .cpp names but need nvcc.
        set_source_files_properties(${source} PROPERTIES LANGUAGE CUDA)
    endif()
    add_executable(${target} EXCLUDE_FROM_ALL ${source})
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    if(is_gradient AND source MATCHES "(^|/)catalog/equity/rough/" AND TARGET ai_factory_cufftdx)
        target_link_libraries(${target} PRIVATE ai_factory_cufftdx)
    endif()
    ai_factory_collect_source_dependencies(dependencies ${source})
    if(NOT dependencies)
        message(FATAL_ERROR
            "No compiled pricing unit found for generator ${target}: ${source}"
        )
    endif()
    target_link_libraries(
        ${target} PRIVATE ${dependencies} ai_factory_price_dataset
        ai_factory_cuda_tuning
    )
    target_compile_features(${target} PRIVATE cxx_std_20)
    set_target_properties(${target} PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED YES
    )
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${source}" generator_source_text)
    if(is_gradient
        OR generator_source_text MATCHES "tools/pricing/price_gradients/generation.cuh")
        target_link_libraries(${target} PRIVATE ai_factory_price_gradient_dataset)
    endif()
    if(NOT AI_FACTORY_REGISTERING_LOCAL_EXPERIMENTS)
        if(is_gradient)
            add_dependencies(price_gradient_generators ${target})
        else()
            add_dependencies(price_generators ${target})
        endif()
    endif()
endfunction()

# Register one model-sample generator against its thin CUDA model binding.
function(add_sample_generator target source)
    if(source MATCHES
        "(catalog|work/catalog)/samples/equity/rough/(rough_heston|quadratic_rough_heston)/")
        # Host N-factor preparation includes CUDA-decorated dynamics types.
        set_source_files_properties(${source} PROPERTIES LANGUAGE CUDA)
    endif()
    add_executable(${target} EXCLUDE_FROM_ALL ${source})
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    ai_factory_collect_source_dependencies(dependencies ${source})
    if(NOT dependencies)
        message(FATAL_ERROR
            "No compiled sample unit found for generator ${target}: ${source}"
        )
    endif()
    target_link_libraries(
        ${target} PRIVATE ${dependencies} ai_factory_sample_dataset
    )
    target_compile_features(${target} PRIVATE cxx_std_20)
    set_target_properties(${target} PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED YES
    )
    if(NOT AI_FACTORY_REGISTERING_LOCAL_EXPERIMENTS)
        add_dependencies(sample_generators ${target})
    endif()
endfunction()


# Read the model's compiled units, independently of the dataset series number.
function(ai_factory_register_generator target kind source primary secondary)
    get_filename_component(leaf "${source}" DIRECTORY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${CMAKE_SOURCE_DIR}/${leaf}/recipe.yaml"
        "${CMAKE_SOURCE_DIR}/${source}")
    if(NOT secondary STREQUAL "none")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            "${CMAKE_SOURCE_DIR}/${leaf}/numerical_rows.hpp")
    endif()
    if(NOT TARGET ai_factory_cufftdx)
        if(source MATCHES "^catalog/multi_asset/")
            return()
        endif()
        if(source MATCHES "^catalog/samples/equity/rough/([^/]+)/"
                AND CMAKE_MATCH_1 IN_LIST _fft_sample_models)
            return()
        endif()
        if(source MATCHES "^catalog/equity/rough/([^/]+)/")
            if(CMAKE_MATCH_1 IN_LIST _fft_pricing_models)
                return()
            endif()
        endif()
    endif()

    if(source MATCHES "^catalog/multi_asset/")
        ai_factory_add_basket(${target} "${source}" ${ARGN})
    elseif(kind STREQUAL "prices" OR kind STREQUAL "price_gradients")
        add_price_generator(${target} "${source}" "${kind}")
        ai_factory_numerical_profile("${target}" "${source}" "${primary}" "${secondary}")
    elseif(kind STREQUAL "samples")
        add_sample_generator(${target} "${source}")
    elseif(kind STREQUAL "correlation_parameters" OR source MATCHES "/factor_parameters/"
           OR source MATCHES "/(constant_rates_01|quadratic_rough_heston_02|[^/]+_multi_[0-9]+)/")
        ai_factory_add_basket_inputs(${target} "${source}" "${kind}")
    else()
        add_parameter_generator(${target} "${source}")
    endif()
    get_target_property(executable_type "${target}" TYPE)
    get_target_property(executable_sources "${target}" SOURCES)
    if(NOT executable_type STREQUAL "EXECUTABLE" OR NOT source IN_LIST executable_sources)
        message(FATAL_ERROR "Wrong executable registered for ${source}")
    endif()
    set_property(GLOBAL APPEND PROPERTY AI_FACTORY_GENERATORS "${target}")
endfunction()

# The catalogue supplies concrete experiments. CapabilityManifest.cmake only
# describes the compiled library, including units with no public dataset yet.
set(_fft_pricing_models ${AI_FACTORY_GENERATED_EQUITY_VOLTERRA_UNITS})
list(TRANSFORM _fft_pricing_models REPLACE "/.*" "")
list(REMOVE_DUPLICATES _fft_pricing_models)
set(_fft_sample_models ${AI_FACTORY_GENERATED_EQUITY_MATHDX_SAMPLE_UNITS})
list(TRANSFORM _fft_sample_models REPLACE "/.*" "")

find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_inventory_script "${CMAKE_SOURCE_DIR}/tools/datasets/generator_inventory.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${_inventory_script}" "${CMAKE_SOURCE_DIR}/catalog/manifest.json")
execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_inventory_script}"
    OUTPUT_FILE "${CMAKE_BINARY_DIR}/CatalogTargets.cmake"
    COMMAND_ERROR_IS_FATAL ANY)
include("${CMAKE_BINARY_DIR}/CatalogTargets.cmake")

get_property(_generators GLOBAL PROPERTY AI_FACTORY_GENERATORS)
list(SORT _generators)
list(LENGTH _generators _generator_count)
list(JOIN _generators "\n" _generator_lines)
file(WRITE "${CMAKE_BINARY_DIR}/generators.txt" "${_generator_lines}\n")
message(STATUS "Catalogue: ${_generator_count} dataset generators")
if(NOT TARGET ai_factory_cufftdx)
    message(STATUS "MathDx disabled: skipping Volterra FFT and multi-asset pricing")
endif()

if(AI_FACTORY_ENABLE_LOCAL_EXPERIMENTS
        AND EXISTS "${CMAKE_SOURCE_DIR}/work/cmake/AIFactoryMultiAssetExperiments.cmake")
    include("${CMAKE_SOURCE_DIR}/work/cmake/AIFactoryMultiAssetExperiments.cmake")
endif()
