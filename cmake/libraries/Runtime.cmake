# Runtime and offline dataset libraries.
# Inspect recipe launch plans without running CUDA or generating a dataset.
add_executable(inspect_pricing_launch_plan EXCLUDE_FROM_ALL
    tools/cuda/inspect_pricing_launch_plan.cpp
)
target_include_directories(
    inspect_pricing_launch_plan
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_include_directories(inspect_pricing_launch_plan SYSTEM PRIVATE
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)
target_link_libraries(inspect_pricing_launch_plan PRIVATE ai_factory_cuda_tuning nlohmann_json::nlohmann_json)
target_compile_features(inspect_pricing_launch_plan PRIVATE cxx_std_20)

# Host-only JSON validation shared by runtime loaders and offline tools.
add_library(ai_factory_dataset_validation STATIC
    src/datasets/validation.cpp
)
target_include_directories(ai_factory_dataset_validation PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(
    ai_factory_dataset_validation PUBLIC nlohmann_json::nlohmann_json
)
target_compile_features(ai_factory_dataset_validation PUBLIC cxx_std_20)
target_compile_options(ai_factory_dataset_validation PRIVATE -O3)

# Independent offline stages: pure sampling, artifact I/O, parameter assembly,
# and price-result assembly.  Generator targets link only the stages they use.
function(ai_factory_add_offline_library target source)
    add_library(${target} STATIC ${source})
    target_include_directories(${target} PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    # Host-side parameter helpers include CUDA-decorated model types.
    # Use the headers belonging to the selected CUDA 12.9 compiler.
    target_include_directories(${target} SYSTEM PUBLIC
        ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    )
    target_link_libraries(${target} PUBLIC nlohmann_json::nlohmann_json)
    target_compile_features(${target} PUBLIC cxx_std_20)
    target_compile_options(${target} PRIVATE -O3)
endfunction()

ai_factory_add_offline_library(
    ai_factory_artifact_io tools/datasets/artifact_io.cpp
)
ai_factory_add_offline_library(
    ai_factory_sampling tools/datasets/sampling.cpp
)
ai_factory_add_offline_library(
    ai_factory_parameter_dataset tools/datasets/parameter_dataset.cpp
)
target_link_libraries(
    ai_factory_parameter_dataset PUBLIC ai_factory_artifact_io ai_factory_sampling
    ai_factory_dataset_validation
)
ai_factory_add_offline_library(
    ai_factory_price_dataset tools/datasets/price_dataset.cpp
)
ai_factory_add_offline_library(ai_factory_implied_volatility src/implied_volatility/european_kernel.cu)
add_executable(enrich_european_dataset EXCLUDE_FROM_ALL tools/datasets/enrich_european_dataset.cpp)
target_link_libraries(enrich_european_dataset PRIVATE ai_factory_implied_volatility)
target_link_libraries(ai_factory_price_dataset PUBLIC ai_factory_implied_volatility)
target_sources(ai_factory_price_dataset PRIVATE tools/datasets/price_delta_dataset.cpp)
target_link_libraries(
    ai_factory_price_dataset PUBLIC
    ai_factory_artifact_io
    ai_factory_dataset_validation
)
ai_factory_add_offline_library(
    ai_factory_sample_dataset tools/datasets/sample_dataset.cpp
)
# Offline gradient artifact assembly reuses the established I/O and dataset validation stages.
ai_factory_add_offline_library(ai_factory_price_gradient_dataset tools/datasets/price_gradients/dataset.cpp)
target_link_libraries(
    ai_factory_price_gradient_dataset
    PUBLIC
        ai_factory_implied_volatility
        ai_factory_artifact_io
        ai_factory_dataset_validation
        ai_factory_cuda_tuning
)
target_link_libraries(
    ai_factory_sample_dataset PUBLIC ai_factory_artifact_io
)

# Compatibility aggregation is intentionally interface-only. New generators
# must depend on the precise stages selected below.
add_library(ai_factory_dataset_core INTERFACE)
target_link_libraries(ai_factory_dataset_core INTERFACE
    ai_factory_parameter_dataset
    ai_factory_price_dataset
    ai_factory_sample_dataset
)

# Parameter-only construction helpers stay outside price-generator builds.
set(_ai_factory_generation_helpers
    autocall_generation
    cir_generation
    cliquet_generation
    g2_generation
    nelson_siegel_generation
    ornstein_uhlenbeck_generation
    range_accrual_generation
    svensson_generation
    vasicek_generation
)
set(_ai_factory_generation_targets)
foreach(helper IN LISTS _ai_factory_generation_helpers)
    set(target ai_factory_${helper})
    add_library(
        ${target} STATIC EXCLUDE_FROM_ALL
        tools/sampling/parameters/${helper}.cpp
    )
    target_include_directories(${target} PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(${target} PUBLIC ai_factory_sampling)
    target_compile_features(${target} PUBLIC cxx_std_20)
    target_compile_options(${target} PRIVATE -O3)
    list(APPEND _ai_factory_generation_targets ${target})
endforeach()
