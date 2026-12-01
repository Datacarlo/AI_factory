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
if(EXISTS "${CMAKE_SOURCE_DIR}/catalog/parameters/model/fixed_income/constant_rate/parameters/constant_rates_01/generator.cpp")
    add_executable(generate_constant_rates_01 EXCLUDE_FROM_ALL
        catalog/parameters/model/fixed_income/constant_rate/parameters/constant_rates_01/generator.cpp
    )
    target_link_libraries(generate_constant_rates_01 PRIVATE
        ai_factory_parameter_dataset ai_factory_dataset_validation
    )
    add_dependencies(parameter_generators generate_constant_rates_01)
endif()

# Core-only factor bases for the five-equity/CIR study.
foreach(core_model IN ITEMS
    equity/markovian/heston
    equity/markovian/bates
    equity/markovian/sabr
    equity/rough/quadratic_rough_heston
    equity/rough/rough_bergomi
    fixed_income/cir
)
    get_filename_component(model_name "${core_model}" NAME)
    set(core_target generate_${model_name}_multi_core_01)
    add_executable(${core_target} EXCLUDE_FROM_ALL
        catalog/parameters/model/${core_model}/factor_parameters/${model_name}_multi_core_01/generator.cpp)
    target_link_libraries(${core_target} PRIVATE
        ai_factory_parameter_dataset ai_factory_dataset_validation)
    add_dependencies(parameter_generators ${core_target})
endforeach()

foreach(basket_family IN ITEMS worst_of_option best_of_option basket_option)
    if(basket_family STREQUAL "worst_of_option")
        set(basket_dataset worst_of_options_multi_01)
    elseif(basket_family STREQUAL "best_of_option")
        set(basket_dataset best_of_options_multi_01)
    else()
        set(basket_dataset basket_options_multi_01)
    endif()
    set(basket_target generate_${basket_dataset})
    add_executable(${basket_target} EXCLUDE_FROM_ALL
        catalog/parameters/product/${basket_family}/${basket_dataset}/generator.cpp)
    target_link_libraries(${basket_target} PRIVATE
        ai_factory_parameter_dataset ai_factory_dataset_validation)
    add_dependencies(parameter_generators ${basket_target})
endforeach()

add_executable(generate_basket_down_and_out_calls_multi_01 EXCLUDE_FROM_ALL
    catalog/parameters/product/basket_down_and_out_call/basket_down_and_out_calls_multi_01/generator.cpp)
target_link_libraries(generate_basket_down_and_out_calls_multi_01 PRIVATE
    ai_factory_parameter_dataset ai_factory_dataset_validation)
add_dependencies(parameter_generators
    generate_basket_down_and_out_calls_multi_01)

add_executable(generate_five_equity_cir_correlations_01 EXCLUDE_FROM_ALL
    catalog/parameters/correlation/five_equity_cir_01/generator.cpp)
target_link_libraries(generate_five_equity_cir_correlations_01 PRIVATE
    ai_factory_correlation_dataset ai_factory_artifact_io)
add_dependencies(parameter_generators
    generate_five_equity_cir_correlations_01)


# Published five-equity/CIR compositions (kernels shared with single-asset models).
if(EXISTS "${CMAKE_SOURCE_DIR}/catalog/multi_asset/worst_of_option/five_equity_cir_worst_of_puts_01/generator.cpp")
    set_source_files_properties(catalog/multi_asset/worst_of_option/five_equity_cir_worst_of_puts_01/generator.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(generate_five_equity_cir_worst_of_puts_01 EXCLUDE_FROM_ALL catalog/multi_asset/worst_of_option/five_equity_cir_worst_of_puts_01/generator.cpp)
    add_dependencies(price_generators generate_five_equity_cir_worst_of_puts_01)
    target_include_directories(generate_five_equity_cir_worst_of_puts_01 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(generate_five_equity_cir_worst_of_puts_01 PRIVATE
        ai_factory_equity_heston_dataset ai_factory_equity_bates_dataset
        ai_factory_equity_sabr_dataset ai_factory_equity_quadratic_rough_heston_dataset
        ai_factory_equity_rough_bergomi_dataset ai_factory_fixed_income_cir_dataset
        ai_factory_product_worst_of_call_dataset ai_factory_correlation_dataset
        ai_factory_multi_asset_price_dataset ai_factory_causal_fft ai_factory_cuda_tuning)
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/catalog/multi_asset/worst_of_option/five_equity_cir_worst_of_calls_01/generator.cpp")
    set_source_files_properties(catalog/multi_asset/worst_of_option/five_equity_cir_worst_of_calls_01/generator.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(generate_five_equity_cir_worst_of_calls_01 EXCLUDE_FROM_ALL catalog/multi_asset/worst_of_option/five_equity_cir_worst_of_calls_01/generator.cpp)
    add_dependencies(price_generators generate_five_equity_cir_worst_of_calls_01)
    target_include_directories(generate_five_equity_cir_worst_of_calls_01 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(generate_five_equity_cir_worst_of_calls_01 PRIVATE
        ai_factory_equity_heston_dataset ai_factory_equity_bates_dataset
        ai_factory_equity_sabr_dataset ai_factory_equity_quadratic_rough_heston_dataset
        ai_factory_equity_rough_bergomi_dataset ai_factory_fixed_income_cir_dataset
        ai_factory_product_worst_of_call_dataset ai_factory_correlation_dataset
        ai_factory_multi_asset_price_dataset ai_factory_causal_fft ai_factory_cuda_tuning)
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/catalog/multi_asset/best_of_option/five_equity_cir_best_of_calls_01/generator.cpp")
    set_source_files_properties(catalog/multi_asset/best_of_option/five_equity_cir_best_of_calls_01/generator.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(generate_five_equity_cir_best_of_calls_01 EXCLUDE_FROM_ALL catalog/multi_asset/best_of_option/five_equity_cir_best_of_calls_01/generator.cpp)
    add_dependencies(price_generators generate_five_equity_cir_best_of_calls_01)
    target_include_directories(generate_five_equity_cir_best_of_calls_01 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(generate_five_equity_cir_best_of_calls_01 PRIVATE
        ai_factory_equity_heston_dataset ai_factory_equity_bates_dataset
        ai_factory_equity_sabr_dataset ai_factory_equity_quadratic_rough_heston_dataset
        ai_factory_equity_rough_bergomi_dataset ai_factory_fixed_income_cir_dataset
        ai_factory_product_best_of_call_dataset ai_factory_correlation_dataset
        ai_factory_multi_asset_price_dataset ai_factory_causal_fft ai_factory_cuda_tuning)
endif()
if(EXISTS "${CMAKE_SOURCE_DIR}/catalog/multi_asset/best_of_option/five_equity_cir_best_of_puts_01/generator.cpp")
    set_source_files_properties(catalog/multi_asset/best_of_option/five_equity_cir_best_of_puts_01/generator.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(generate_five_equity_cir_best_of_puts_01 EXCLUDE_FROM_ALL catalog/multi_asset/best_of_option/five_equity_cir_best_of_puts_01/generator.cpp)
    add_dependencies(price_generators generate_five_equity_cir_best_of_puts_01)
    target_include_directories(generate_five_equity_cir_best_of_puts_01 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(generate_five_equity_cir_best_of_puts_01 PRIVATE
        ai_factory_equity_heston_dataset ai_factory_equity_bates_dataset
        ai_factory_equity_sabr_dataset ai_factory_equity_quadratic_rough_heston_dataset
        ai_factory_equity_rough_bergomi_dataset ai_factory_fixed_income_cir_dataset
        ai_factory_product_best_of_call_dataset ai_factory_correlation_dataset
        ai_factory_multi_asset_price_dataset ai_factory_causal_fft ai_factory_cuda_tuning)
endif()


if(EXISTS "${CMAKE_SOURCE_DIR}/catalog/multi_asset/basket_option/five_equity_cir_basket_calls_01/generator.cpp")
    set_source_files_properties(catalog/multi_asset/basket_option/five_equity_cir_basket_calls_01/generator.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(generate_five_equity_cir_basket_calls_01 EXCLUDE_FROM_ALL catalog/multi_asset/basket_option/five_equity_cir_basket_calls_01/generator.cpp)
    add_dependencies(price_generators generate_five_equity_cir_basket_calls_01)
    target_include_directories(generate_five_equity_cir_basket_calls_01 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(generate_five_equity_cir_basket_calls_01 PRIVATE
        ai_factory_equity_heston_dataset ai_factory_equity_bates_dataset
        ai_factory_equity_sabr_dataset ai_factory_equity_quadratic_rough_heston_dataset
        ai_factory_equity_rough_bergomi_dataset ai_factory_fixed_income_cir_dataset
        ai_factory_product_basket_call_dataset ai_factory_correlation_dataset
        ai_factory_multi_asset_price_dataset ai_factory_causal_fft ai_factory_cuda_tuning)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/catalog/multi_asset/basket_option/five_equity_cir_basket_puts_01/generator.cpp")
    set_source_files_properties(catalog/multi_asset/basket_option/five_equity_cir_basket_puts_01/generator.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(generate_five_equity_cir_basket_puts_01 EXCLUDE_FROM_ALL catalog/multi_asset/basket_option/five_equity_cir_basket_puts_01/generator.cpp)
    add_dependencies(price_generators generate_five_equity_cir_basket_puts_01)
    target_include_directories(generate_five_equity_cir_basket_puts_01 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(generate_five_equity_cir_basket_puts_01 PRIVATE
        ai_factory_equity_heston_dataset ai_factory_equity_bates_dataset
        ai_factory_equity_sabr_dataset ai_factory_equity_quadratic_rough_heston_dataset
        ai_factory_equity_rough_bergomi_dataset ai_factory_fixed_income_cir_dataset
        ai_factory_product_basket_call_dataset ai_factory_correlation_dataset
        ai_factory_multi_asset_price_dataset ai_factory_causal_fft ai_factory_cuda_tuning)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/catalog/multi_asset/basket_down_and_out_call/five_equity_cir_basket_down_and_out_calls_01/generator.cpp")
    set_source_files_properties(catalog/multi_asset/basket_down_and_out_call/five_equity_cir_basket_down_and_out_calls_01/generator.cpp PROPERTIES LANGUAGE CUDA)
    add_executable(generate_five_equity_cir_basket_down_and_out_calls_01 EXCLUDE_FROM_ALL catalog/multi_asset/basket_down_and_out_call/five_equity_cir_basket_down_and_out_calls_01/generator.cpp)
    add_dependencies(price_generators generate_five_equity_cir_basket_down_and_out_calls_01)
    target_include_directories(generate_five_equity_cir_basket_down_and_out_calls_01 PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(generate_five_equity_cir_basket_down_and_out_calls_01 PRIVATE
        ai_factory_equity_heston_dataset ai_factory_equity_bates_dataset
        ai_factory_equity_sabr_dataset ai_factory_equity_quadratic_rough_heston_dataset
        ai_factory_equity_rough_bergomi_dataset ai_factory_fixed_income_cir_dataset
        ai_factory_dataset_validation ai_factory_correlation_dataset
        ai_factory_multi_asset_price_dataset ai_factory_causal_fft ai_factory_cuda_tuning)
endif()

# Register opt-in local experiments after the published catalogue so they can
# skip names already owned by public generators.
if(AI_FACTORY_ENABLE_LOCAL_EXPERIMENTS
    AND EXISTS "${CMAKE_SOURCE_DIR}/work/cmake/AIFactoryMultiAssetExperiments.cmake")
    include("${CMAKE_SOURCE_DIR}/work/cmake/AIFactoryMultiAssetExperiments.cmake")
endif()

include(${CMAKE_SOURCE_DIR}/cmake/AIFactoryHomogeneousMultiAsset.cmake)
include(${CMAKE_SOURCE_DIR}/cmake/AIFactoryMultiAssetNovember27.cmake)
