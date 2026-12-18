// Generic one-block-per-(row,sensitivity) first-order Monte Carlo kernel.
#pragma once

#include "cuda/cuda_kernel_diagnostics.cuh"
#include "monte_carlo/block_preparation_workspace.cuh"
#include "monte_carlo/price_gradients/carry_pair.hpp"
#include "monte_carlo/price_gradients/device_prepared_terminal_price_kernel.cuh"
#include "equity/price_gradients/device_preparation.cuh"
#include "monte_carlo/price_gradients/terminal_sensitivity_policy.cuh"
#include "philox/distributions.cuh"
#include "price_gradients/device_prepared_launch.cuh"
#include "price_gradients/launch.cuh"
#include "monte_carlo/reductions.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ai_factory::workbench::monte_carlo::price_gradients {

namespace pg = ::ai_factory::workbench::price_gradients;
namespace preparation =
    ::ai_factory::workbench::equity::price_gradients::device_preparation;

namespace first_sensitivity_detail {

template<typename Policy, typename Preparation, typename Inputs>
__device__ __noinline__ int prepare_row(
    Inputs inputs,
    DevicePreparedPlan plan,
    std::size_t row,
    std::size_t sensitivity_index,
    typename Policy::Nodes* nodes,
    typename Policy::Stencil* stencil,
    typename Policy::PreparedRow* prepared,
    pg::CentralRequirement* central_requirement,
    bool computes_central_price,
    DevicePreparedStencilOutputs<3U> stencil_outputs
) {
    int preparation_error = preparation::valid;
    pg::SensitivityTask<typename Preparation::Scenario, 3U> task{};
    const bool row_valid = build_terminal_sensitivity_task<
        pg::SensitivityOrders::first,
        decltype(inputs),
        Preparation
    >(
        inputs,
        plan,
        row,
        sensitivity_index,
        task,
        preparation_error
    );
    if (row_valid) {
        if constexpr (requires { Policy::prepare_carry(task); }) {
            Policy::prepare_carry(task);
        }
        *nodes = task.nodes;
        *stencil = task.stencil;
        // A path policy may refine the preparation's conservative requirement.
        // Preserve the default for policies that need the central state/payoff.
        if constexpr (requires { Policy::central_requirement(task.stencil); }) {
            task.central_requirement = Policy::central_requirement(task.stencil);
        }
        *central_requirement = computes_central_price
            ? pg::CentralRequirement::payoff
            : task.central_requirement;
        *prepared = Policy::prepare(
            nodes,
            stencil,
            plan.time,
            *central_requirement != pg::CentralRequirement::none
        );
        stencil_outputs.stencils[
            row * plan.sensitivity_count + sensitivity_index
        ] = *stencil;
    } else {
        preparation::record_error(
            stencil_outputs.error,
            preparation_error,
            row,
            sensitivity_index
        );
    }
    return row_valid;
}

__device__ __forceinline__ void store_moments(
    double sum, double square_sum,
    const pg::LaunchConfiguration& launch, pg::Outputs outputs,
    std::size_t row, std::size_t sensitivity_index,
    std::size_t sensitivity_count, bool price
) {
    const auto moments = reductions::reduce_block(
        sum, square_sum
    );
    if (threadIdx.x == 0U) {
        double value = 0.0;
        double error = 0.0;
        reductions::compute_statistics(
            moments,
            launch.paths_per_price,
            value,
            error,
            launch.paths_per_price / blockDim.x
                + (launch.paths_per_price % blockDim.x != 0U)
        );
        if (price) {
            outputs.prices[row] = static_cast<float>(value);
            outputs.price_standard_errors[row] = static_cast<float>(error);
        } else {
            const auto index = row * sensitivity_count + sensitivity_index;
            outputs.gradients[index] = static_cast<float>(value);
            outputs.gradient_standard_errors[index] = static_cast<float>(error);
        }
    }
    __syncthreads();
}

template<
    typename Policy,
    bool ComputesCentralPrice,
    bool IncludeCentral,
    bool IncludePayoff>
__device__ __forceinline__ void evaluate_and_reduce(
    const typename Policy::PreparedRow& prepared,
    philox::PhiloxKey key,
    const pg::LaunchConfiguration& launch,
    pg::Outputs outputs,
    std::size_t row,
    std::size_t sensitivity_index,
    std::size_t sensitivity_count
) {
    constexpr unsigned int price_channels = ComputesCentralPrice ? 1U : 0U;
    constexpr unsigned int channel_count = 1U + price_channels;
    double sums[channel_count]{};
    double squares[channel_count]{};
    for (std::size_t path = threadIdx.x;
         path < launch.paths_per_price;
         path += blockDim.x) {
        const auto result = Policy::template evaluate_path<
            IncludeCentral, IncludePayoff
        >(prepared, key, path);
        if constexpr (ComputesCentralPrice) {
            const double price = static_cast<double>(result.price);
            sums[0U] += price;
            squares[0U] += price * price;
        }
        const double sensitivity = static_cast<double>(result.sensitivity);
        sums[price_channels] += sensitivity;
        squares[price_channels] += sensitivity * sensitivity;
    }
    #pragma unroll
    for (unsigned int channel = 0U;
         channel < channel_count;
         ++channel) {
        store_moments(
            sums[channel], squares[channel], launch, outputs, row,
            sensitivity_index, sensitivity_count,
            ComputesCentralPrice && channel == 0U
        );
    }
}

// One trajectory feeds both three-point stencils. Keep the path-to-thread
// mapping and the reduction order of the single-sensitivity kernel.
template<typename Policy, typename Preparation, typename Inputs>
__global__ void carry_kernel(
    Inputs inputs, DevicePreparedPlan plan, pg::LaunchConfiguration launch,
    pg::Outputs outputs, DevicePreparedStencilOutputs<3U> stencil_outputs,
    CarryPair pair
) {
    __shared__ typename Policy::Nodes nodes[2];
    __shared__ typename Policy::Stencil stencils[2];
    __shared__ typename Policy::PreparedRow prepared[2];
    __shared__ pg::CentralRequirement requirements[2];
    __shared__ int valid;

    for (std::size_t local = blockIdx.x; local < launch.result_count;
         local += gridDim.x) {
        const auto row = launch.result_offset + local;
        if (threadIdx.x == 0U) {
            valid = 1;
            for (unsigned int i = 0U; i < 2U; ++i) {
                valid &= prepare_row<Policy, Preparation>(
                    inputs, plan, row, i == 0U ? pair.first : pair.second,
                    nodes + i, stencils + i, prepared + i, requirements + i,
                    true, stencil_outputs
                );
            }
        }
        __syncthreads();
        if (valid) {
            const auto key = philox::make_key(launch.base_seed + inputs.source_row(row));
            // FP64 is confined to the block moments, as for individual bumps.
            double sums[3]{}, squares[3]{};
            for (std::size_t path = threadIdx.x; path < launch.paths_per_price;
                 path += blockDim.x) {
                const auto values = Policy::evaluate_carry(
                    prepared[0], prepared[1], key, path
                );
                #pragma unroll
                for (unsigned int i = 0U; i < 3U; ++i) {
                    const double value = values[i];
                    sums[i] += value;
                    squares[i] += value * value;
                }
            }
            // Only the owner of the first sensitivity writes the central price.
            if (pair.first == 0U) {
                store_moments(sums[0], squares[0], launch, outputs, row,
                              0U, plan.sensitivity_count, true);
            }
            store_moments(sums[1], squares[1], launch, outputs, row,
                          pair.first, plan.sensitivity_count, false);
            store_moments(sums[2], squares[2], launch, outputs, row,
                          pair.second, plan.sensitivity_count, false);
        }
        __syncthreads();
    }
}

template<typename Policy, typename Preparation, typename Inputs>
__global__ void kernel(
    Inputs inputs,
    DevicePreparedPlan plan,
    pg::LaunchConfiguration launch,
    pg::Outputs outputs,
    DevicePreparedStencilOutputs<3U> stencil_outputs,
    std::uint64_t base_seed,
    BlockPreparationWorkspace workspace,
    CarryPair pair
) {
    __shared__ typename Policy::Nodes nodes;
    __shared__ typename Policy::Stencil stencil;
    __shared__ typename Policy::PreparedRow prepared;
    __shared__ philox::PhiloxKey key;
    __shared__ pg::CentralRequirement central_requirement;
    __shared__ int row_valid;

    std::size_t sensitivity_index = blockIdx.y;
    if (pair.first < pair.second) {
        if (sensitivity_index >= pair.first) ++sensitivity_index;
        if (sensitivity_index >= pair.second) ++sensitivity_index;
    }
    if (sensitivity_index >= plan.sensitivity_count) return;
    const bool computes_central_price = sensitivity_index == 0U;
    for (std::size_t local_row = blockIdx.x;
         local_row < launch.result_count;
         local_row += gridDim.x) {
        const std::size_t row = launch.result_offset + local_row;
        if (threadIdx.x == 0U) {
            row_valid = prepare_row<Policy, Preparation>(
                inputs,
                plan,
                row,
                sensitivity_index,
                &nodes,
                &stencil,
                &prepared,
                &central_requirement,
                computes_central_price,
                stencil_outputs
            );
            if (row_valid) key = philox::make_key(base_seed + inputs.source_row(row));
        }
        __syncthreads();
        if (!row_valid) {
            __syncthreads();
            continue;
        }
        if constexpr (requires { Policy::prepare_block(prepared, workspace.block(0U), workspace.stride); }) {
            Policy::prepare_block(prepared,
                workspace.block(blockIdx.y * gridDim.x + blockIdx.x), workspace.stride);
        }
        if (computes_central_price) {
            evaluate_and_reduce<Policy, true, true, true>(
                prepared, key, launch, outputs, row, sensitivity_index,
                plan.sensitivity_count
            );
        } else if (central_requirement == pg::CentralRequirement::payoff) {
            evaluate_and_reduce<Policy, false, true, true>(
                prepared, key, launch, outputs, row, sensitivity_index,
                plan.sensitivity_count
            );
        } else if (central_requirement == pg::CentralRequirement::state) {
            evaluate_and_reduce<Policy, false, true, false>(
                prepared, key, launch, outputs, row, sensitivity_index,
                plan.sensitivity_count
            );
        } else {
            evaluate_and_reduce<Policy, false, false, false>(
                prepared, key, launch, outputs, row, sensitivity_index,
                plan.sensitivity_count
            );
        }
    }
}

}  // namespace first_sensitivity_detail

template<typename Policy, typename Preparation, typename Inputs>
void launch_device_prepared_first_sensitivities(
    Inputs inputs,
    DevicePreparedPlan plan,
    const pg::LaunchConfiguration& configuration,
    pg::Outputs outputs,
    DevicePreparedStencilOutputs<3U> stencil_outputs,
    const char* kernel_name,
    const char* variant,
    BlockPreparationWorkspace workspace = {},
    CarryPair requested = {}
) {
    if (plan.sensitivity_count == 0U) {
        if constexpr (requires { typename Policy::CentralPolicy; }) {
            const auto function = detail::central_price_kernel<
                typename Policy::CentralPolicy, Preparation, Inputs
            >;
            const std::size_t blocks = std::min(
                configuration.result_count, configuration.block_count
            );
            const std::size_t shared = 2U
                * (configuration.threads_per_block / 32U) * sizeof(double);
            report_cuda_kernel_launch_if_enabled(
                kernel_name, variant, function,
                dim3(static_cast<unsigned int>(blocks)),
                dim3(configuration.threads_per_block), shared
            );
            function<<<blocks, configuration.threads_per_block, shared>>>(
                inputs, plan, configuration, outputs, stencil_outputs,
                configuration.base_seed, workspace
            );
            check_cuda(cudaGetLastError(), kernel_name);
            return;
        } else {
            throw std::invalid_argument(
                "This sensitivity policy does not provide a central-only path."
            );
        }
    }
    if (configuration.block_count < plan.sensitivity_count) {
        throw std::invalid_argument(
            "The block cap cannot cover every selected sensitivity."
        );
    }
    const std::size_t x_blocks = std::min(
        configuration.result_count,
        configuration.block_count / plan.sensitivity_count
    );
    const std::size_t shared = 2U
        * (configuration.threads_per_block / 32U) * sizeof(double);
    CarryPair pair{};
    if constexpr (requires { requires Policy::kShareCarry; }) {
        if (requested.selected()) {
            pair = requested;
            const auto carry = first_sensitivity_detail::carry_kernel<
                Policy, Preparation, Inputs
            >;
            report_cuda_kernel_launch_if_enabled(
                kernel_name, "shared-carry", carry,
                dim3(static_cast<unsigned int>(x_blocks)),
                dim3(configuration.threads_per_block), shared
            );
            carry<<<x_blocks, configuration.threads_per_block, shared>>>(
                inputs, plan, configuration, outputs, stencil_outputs, pair
            );
            check_cuda(cudaGetLastError(), kernel_name);
            if (plan.sensitivity_count == 2U) return;
        }
    }
    const auto remaining = plan.sensitivity_count - (pair.selected() ? 2U : 0U);
    const auto function =
        first_sensitivity_detail::kernel<Policy, Preparation, Inputs>;
    const dim3 grid(
        static_cast<unsigned int>(x_blocks),
        static_cast<unsigned int>(remaining)
    );
    report_cuda_kernel_launch_if_enabled(
        kernel_name,
        variant,
        function,
        grid,
        dim3(configuration.threads_per_block),
        shared
    );
    function<<<grid, configuration.threads_per_block, shared>>>(
        inputs,
        plan,
        configuration,
        outputs,
        stencil_outputs,
        configuration.base_seed, workspace, pair
    );
    check_cuda(cudaGetLastError(), kernel_name);
}

}  // namespace ai_factory::workbench::monte_carlo::price_gradients
