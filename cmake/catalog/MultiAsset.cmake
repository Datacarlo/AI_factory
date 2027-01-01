# Joint-model pricing is a distinct composition domain.
ai_factory_add_dataset_library(
    ai_factory_correlation_dataset src/correlation/dataset.cpp
)
ai_factory_add_dataset_library(
    ai_factory_product_worst_of_call_dataset
    src/product/worst_of_call/dataset.cpp
)
ai_factory_add_dataset_library(
    ai_factory_product_best_of_call_dataset
    src/product/best_of_call/dataset.cpp
)
ai_factory_add_dataset_library(
    ai_factory_product_basket_call_dataset
    src/product/basket_call/dataset.cpp
)
ai_factory_add_dataset_library(
    ai_factory_product_multi_asset_autocall_dataset
    src/product/multi_asset_autocall/dataset.cpp
)
ai_factory_add_offline_library(
    ai_factory_multi_asset_price_dataset
    tools/datasets/multi_asset_price_dataset.cpp
)
target_link_libraries(ai_factory_multi_asset_price_dataset PUBLIC
    ai_factory_artifact_io ai_factory_dataset_validation
)

# Factorized scenarios reuse model loaders and the existing correlated kernels.
ai_factory_add_dataset_library(
    ai_factory_fixed_income_constant_rate_dataset
    src/model/fixed_income/constant_rate/dataset.cpp
)

add_custom_target(homogeneous_multi_mothers)
add_custom_target(homogeneous_multi_prices)

# Retain the original group targets and link order of the historical baskets.
function(ai_factory_add_basket_inputs target source kind)
    add_executable(${target} EXCLUDE_FROM_ALL ${source})
    if(kind STREQUAL "correlation_parameters")
        target_link_libraries(${target} PRIVATE ai_factory_correlation_dataset ai_factory_artifact_io)
    else()
        if(target STREQUAL "generate_quadratic_rough_heston_02")
            target_link_libraries(${target} PRIVATE ai_factory_equity_quadratic_rough_heston_dataset)
        endif()
        target_link_libraries(${target} PRIVATE ai_factory_parameter_dataset ai_factory_dataset_validation)
    endif()
    if(NOT source MATCHES "(_multi_core_01|five_equity_cir_01|constant_rates_01)/"
       AND NOT source MATCHES "/(worst_of_option|best_of_option|basket_option|basket_down_and_out_call)/[^/]+_multi_01/")
        target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
        add_dependencies(homogeneous_multi_mothers ${target})
    endif()
    add_dependencies(parameter_generators ${target})
endfunction()

function(ai_factory_add_basket target source)
    set(models ${ARGN})
    list(POP_BACK models rate)
    list(REMOVE_DUPLICATES models)
    list(LENGTH models count)
    set(loaders)
    foreach(model IN LISTS models)
        list(APPEND loaders ai_factory_equity_${model}_dataset)
    endforeach()
    list(APPEND loaders ai_factory_fixed_income_${rate}_dataset)
    set(product)
    if(source MATCHES "/(worst_of|best_of|basket)_option/")
        set(product ai_factory_product_${CMAKE_MATCH_1}_call_dataset)
    elseif(source MATCHES "/multi_asset_[a-z_]+autocall/")
        set(product ai_factory_product_multi_asset_autocall_dataset)
    elseif(NOT source MATCHES "/basket_down_and_out_call/")
        message(FATAL_ERROR "Unknown basket payoff: ${source}")
    endif()
    set(shared ai_factory_correlation_dataset ai_factory_multi_asset_price_dataset
        ai_factory_causal_fft ai_factory_cuda_tuning)
    set_source_files_properties(${source} PROPERTIES LANGUAGE CUDA)
    add_executable(${target} EXCLUDE_FROM_ALL ${source})
    target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
    if(count EQUAL 1)
        target_link_libraries(${target} PRIVATE ${loaders} ${shared} ai_factory_dataset_validation ${product})
        add_dependencies(homogeneous_multi_prices ${target})
    else()
        if(NOT product)
            set(product ai_factory_dataset_validation)
        endif()
        target_link_libraries(${target} PRIVATE ${loaders} ${product} ${shared})
    endif()
    add_dependencies(price_generators ${target})
endfunction()
