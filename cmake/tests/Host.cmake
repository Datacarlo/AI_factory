# Host contracts, offline dataset stages and Python checks.
add_custom_target(ai_factory_tests)
add_custom_target(ai_factory_host_tests)
add_custom_target(ai_factory_cuda_tests)
add_custom_target(common_cuda_tests)
add_custom_target(equity_tests)
add_custom_target(fixed_income_tests)
add_dependencies(ai_factory_tests
    ai_factory_host_tests
    ai_factory_cuda_tests
)
add_dependencies(ai_factory_cuda_tests
    common_cuda_tests
    equity_tests
    fixed_income_tests
)


add_executable(test_row_index_plan EXCLUDE_FROM_ALL
    tests/common/row_index_plan_test.cpp)
target_include_directories(test_row_index_plan PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(test_row_index_plan PRIVATE ai_factory_runtime)
target_compile_features(test_row_index_plan PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_row_index_plan)
add_test(NAME row_index_plan COMMAND test_row_index_plan)
set_tests_properties(row_index_plan PROPERTIES
    LABELS "workbench;offline;mapping" TIMEOUT 30)

add_executable(test_pricing_launch_plan EXCLUDE_FROM_ALL tests/cuda/pricing_launch_plan_test.cpp)
target_include_directories(test_pricing_launch_plan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_pricing_launch_plan PRIVATE ai_factory_cuda_tuning nlohmann_json::nlohmann_json)
target_compile_features(test_pricing_launch_plan PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_pricing_launch_plan)
add_test(NAME pricing_launch_plan COMMAND test_pricing_launch_plan)
set_tests_properties(pricing_launch_plan PROPERTIES LABELS "workbench;offline;cuda-planning" TIMEOUT 30)

add_dependencies(ai_factory_host_tests inspect_pricing_launch_plan)
foreach(rough_model IN ITEMS rough_heston rough_sabr)
    add_test(NAME pricing_launch_plan_${rough_model}_delta
        COMMAND inspect_pricing_launch_plan ${rough_model}/european_option 2 --price-delta)
    set_tests_properties(pricing_launch_plan_${rough_model}_delta PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        LABELS "workbench;offline;cuda-planning;price_delta" TIMEOUT 30)
endforeach()

add_executable(
    test_dataset_catalog
    EXCLUDE_FROM_ALL
    tests/datasets/catalog_contract_test.cpp
)
target_include_directories(test_dataset_catalog PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(
    test_dataset_catalog
    PRIVATE ai_factory_dataset_core
)
target_compile_features(test_dataset_catalog PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_dataset_catalog)
add_test(
    NAME dataset_catalog
    COMMAND test_dataset_catalog
)
set_tests_properties(dataset_catalog PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    LABELS "workbench;catalog"
)

function(add_offline_stage_test stage library source)
    set(target test_${stage}_stage)
    add_executable(
        ${target} EXCLUDE_FROM_ALL ${source}
    )
    target_link_libraries(${target} PRIVATE ${library})
    target_compile_features(${target} PRIVATE cxx_std_20)
    add_dependencies(ai_factory_host_tests ${target})
    add_test(NAME ${stage}_stage COMMAND ${target})
    set_tests_properties(${stage}_stage PROPERTIES
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        LABELS "workbench;offline;${stage}"
        TIMEOUT 30
    )
endfunction()
add_offline_stage_test(sampling ai_factory_sampling
    tests/datasets/parameter_row_sampling_test.cpp)
add_offline_stage_test(artifact_io ai_factory_artifact_io
    tests/datasets/artifact_io_stage_test.cpp)
add_offline_stage_test(parameter_dataset ai_factory_parameter_dataset
    tests/datasets/parameter_dataset_stage_test.cpp)
add_offline_stage_test(sample_dataset ai_factory_sample_dataset
    tests/datasets/sample_dataset_stage_test.cpp)
add_offline_stage_test(price_dataset ai_factory_price_dataset
    tests/datasets/price_dataset_stage_test.cpp)
add_offline_stage_test(price_delta_dataset ai_factory_price_dataset
    tests/datasets/price_delta_dataset_stage_test.cpp)

add_executable(test_multi_asset_rate_price_dataset EXCLUDE_FROM_ALL
    tests/datasets/multi_asset_rate_price_dataset_test.cpp)
target_include_directories(test_multi_asset_rate_price_dataset PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_multi_asset_rate_price_dataset PRIVATE
    ai_factory_multi_asset_price_dataset)
target_compile_features(test_multi_asset_rate_price_dataset PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_multi_asset_rate_price_dataset)
add_test(NAME multi_asset_rate_price_dataset
    COMMAND test_multi_asset_rate_price_dataset)
set_tests_properties(multi_asset_rate_price_dataset PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    LABELS "workbench;offline;multi_asset;fixed_income" TIMEOUT 30)

add_executable(test_multi_asset_autocall_dataset EXCLUDE_FROM_ALL
    tests/datasets/multi_asset_autocall_dataset_test.cpp)
target_include_directories(test_multi_asset_autocall_dataset PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_multi_asset_autocall_dataset PRIVATE
    ai_factory_product_multi_asset_autocall_dataset ai_factory_multi_asset_price_dataset)
target_compile_features(test_multi_asset_autocall_dataset PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_multi_asset_autocall_dataset)
add_test(NAME multi_asset_autocall_dataset COMMAND test_multi_asset_autocall_dataset)
set_tests_properties(multi_asset_autocall_dataset PROPERTIES
    LABELS "workbench;offline;multi_asset;autocall" TIMEOUT 30)

add_executable(test_sample_host_memory EXCLUDE_FROM_ALL
    tests/sampling/host_memory_test.cpp)
target_include_directories(test_sample_host_memory PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(test_sample_host_memory PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_sample_host_memory)
add_test(NAME sample_host_memory COMMAND test_sample_host_memory)
set_tests_properties(sample_host_memory PROPERTIES
    LABELS "workbench;offline;sampling" TIMEOUT 30)

add_executable(test_numerical_replay EXCLUDE_FROM_ALL
    tests/datasets/numerical_replay_test.cpp)
target_link_libraries(test_numerical_replay PRIVATE ai_factory_runtime)
target_compile_features(test_numerical_replay PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_numerical_replay)
add_test(NAME numerical_replay COMMAND test_numerical_replay)
set_tests_properties(numerical_replay PROPERTIES
    LABELS "workbench;offline;generation" TIMEOUT 30)

add_executable(test_generation_checkpoint EXCLUDE_FROM_ALL
    tests/datasets/generation_checkpoint_test.cpp)
target_include_directories(test_generation_checkpoint PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_generation_checkpoint PRIVATE
    nlohmann_json::nlohmann_json)
target_compile_features(test_generation_checkpoint PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_generation_checkpoint)
add_test(NAME generation_checkpoint COMMAND test_generation_checkpoint)
set_tests_properties(generation_checkpoint PROPERTIES
    LABELS "workbench;offline;generation" TIMEOUT 30)

add_executable(
    test_dataset_loaders EXCLUDE_FROM_ALL tests/datasets/dataset_loaders_test.cpp
)
ai_factory_collect_source_dependencies(
    dataset_loader_dependencies tests/datasets/dataset_loaders_test.cpp
)
target_link_libraries(
    test_dataset_loaders PRIVATE ${dataset_loader_dependencies}
)
target_compile_features(test_dataset_loaders PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_dataset_loaders)
add_test(NAME dataset_loaders COMMAND test_dataset_loaders)
set_tests_properties(dataset_loaders PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    LABELS "workbench;dataset"
)

add_executable(test_factorized_model_loaders EXCLUDE_FROM_ALL
    tests/datasets/factorized_model_loaders_test.cpp)
ai_factory_collect_source_dependencies(factorized_loader_dependencies
    tests/datasets/factorized_model_loaders_test.cpp)
target_link_libraries(test_factorized_model_loaders PRIVATE
    ${factorized_loader_dependencies})
target_compile_features(test_factorized_model_loaders PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_factorized_model_loaders)
add_test(NAME factorized_model_loaders COMMAND test_factorized_model_loaders)
set_tests_properties(factorized_model_loaders PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    LABELS "workbench;dataset;factorized" TIMEOUT 60
    SKIP_RETURN_CODE 77)

add_executable(
    test_simulation_schedule_validation
    EXCLUDE_FROM_ALL
    tests/cuda/simulation_schedule_validation_test.cpp
)
set_source_files_properties(
    tests/cuda/simulation_schedule_validation_test.cpp
    PROPERTIES LANGUAGE CUDA
)
target_include_directories(
    test_simulation_schedule_validation
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(
    test_simulation_schedule_validation
    PRIVATE ai_factory_runtime
)
target_compile_features(
    test_simulation_schedule_validation PRIVATE cxx_std_20
)
add_dependencies(
    ai_factory_host_tests test_simulation_schedule_validation
)
add_test(
    NAME simulation_schedule_validation
    COMMAND test_simulation_schedule_validation
)
set_tests_properties(simulation_schedule_validation PROPERTIES
    LABELS "workbench;simulation;launch_validation"
)

add_executable(
    test_rough_sabr_dataset_loader
    EXCLUDE_FROM_ALL
    tests/datasets/rough_sabr_dataset_loader_test.cpp
)
target_link_libraries(
    test_rough_sabr_dataset_loader
    PRIVATE ai_factory_equity_rough_sabr_dataset
)
target_compile_features(test_rough_sabr_dataset_loader PRIVATE cxx_std_20)
add_dependencies(ai_factory_host_tests test_rough_sabr_dataset_loader)
add_test(
    NAME rough_sabr_dataset_loader
    COMMAND test_rough_sabr_dataset_loader
)
set_tests_properties(rough_sabr_dataset_loader PROPERTIES
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    LABELS "workbench;dataset;rough_sabr"
)
# Python dataset-generation contract checks.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    if(AI_FACTORY_BUILD_CATALOG)
        add_test(NAME generator_inventory
            COMMAND ${Python3_EXECUTABLE} -B -m unittest discover
                -s tests/datasets -p test_generator_inventory.py)
        set_tests_properties(generator_inventory PROPERTIES
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            ENVIRONMENT "AI_FACTORY_BUILD_DIR=${CMAKE_BINARY_DIR}"
            LABELS "workbench;offline;generation" TIMEOUT 60)
    endif()
    add_dependencies(common_cuda_tests enrich_european_dataset)
    add_test(NAME european_implied_volatility
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/datasets/european_implied_volatility.py
                $<TARGET_FILE:enrich_european_dataset>)
    set_tests_properties(european_implied_volatility PROPERTIES LABELS "workbench;cuda;dataset")
    foreach(stage IN ITEMS
            artifact_publication
            catalog_generation
            catalog_selection
            dataset_provenance
            generation_progress
            metadata_schemas)
        add_test(NAME ${stage}
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s tests/datasets -p test_${stage}.py)
        set_tests_properties(${stage} PROPERTIES
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            LABELS "workbench;offline;generation" TIMEOUT 30)
    endforeach()

endif()
