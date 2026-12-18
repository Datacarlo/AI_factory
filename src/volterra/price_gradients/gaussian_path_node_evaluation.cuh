// Path-product evaluation on a cached Gaussian-Volterra convolution.
#pragma once

#include "volterra/hybrid_path_simulation.cuh"
#include "volterra/pricing_row.cuh"
#include "volterra/price_gradients/path_node_evaluation.cuh"

namespace ai_factory::workbench::volterra::price_gradients {

template<typename KernelPolicy, typename ModelPathPolicy,
         typename ProductPolicy, typename HybridSchedule>
struct GaussianPathEvaluation {
    using NodePolicy = RoughPathPayoffNodePolicy<
        ModelPathPolicy, ProductPolicy, HybridSchedule
    >;
    static constexpr bool kReuseCentralValue = false;
    static constexpr bool kBatchSharedPath = true;
    using Metadata = typename NodePolicy::Metadata;
    static constexpr bool kSharedCarry = requires (typename ModelPathPolicy::PreparedModel model) {
        ModelPathPolicy::observation_carry(model);
    };
    // Central path and two centered differences fit in a register-friendly group.
    static constexpr std::size_t kBatchCapacity = kSharedCarry ? 5U : 8U;

    // A rate or dividend bump leaves the volatility path and innovations
    // unchanged only for policies that apply carry at observation time.
    template<typename Adapter, typename Row>
    static void share_carry_nodes(Row& row) {
        if constexpr (kSharedCarry) {
            static_assert(Adapter::kMultiplicativeSpot);
            const auto& base = row.scenarios[0U];
            for (std::size_t i = 1U; i < row.node_count; ++i) {
                auto& node = row.scenarios[i];
                if (node.reuse_central || node.step_count != base.step_count
                    || row.kernel_indices[i] != row.kernel_indices[0U]) continue;
                auto model = node.model;
                if (model.risk_free_rate == base.model.risk_free_rate
                    && model.dividend_yield == base.model.dividend_yield) continue;
                model.risk_free_rate = base.model.risk_free_rate;
                model.dividend_yield = base.model.dividend_yield;
                node.reuse_central = Adapter::same_dynamics(model, base.model);
            }
        }
    }

    template<std::size_t FixedCount = 0U, typename TerminalRow>
    __device__ static void evaluate_batch(
        const TerminalRow& terminal_row,
        const typename ModelPathPolicy::PreparedModel* models,
        const Metadata* metadata,
        const std::uint16_t* indices,
        std::size_t count,
        std::size_t path,
        const float* variances,
        hybrid_fft::FftPathConvolution convolution,
        float* values
    ) {
        RoughPathPayoffBatch<
            ModelPathPolicy, ProductPolicy, HybridSchedule, FixedCount
        > batch{};
        for (std::size_t i = 0U; i < (FixedCount ? FixedCount : count); ++i) {
            const auto index = indices[i];
            if constexpr (kSharedCarry)
                batch.add(metadata[index], ModelPathPolicy::observation_carry(models[index]));
            else
                batch.add(metadata[index]);
        }
        const auto& model = models[0U];
        const auto& schedule = metadata[indices[0U]].schedule;
        PricingRow<
            KernelPolicy, ModelPathPolicy, ProductPolicy,
            HybridSchedule
        > row{
            terminal_row.kernel, model, batch.slots[0U].product,
            schedule, terminal_row.key, terminal_row.sqrt_time_step
        };
        const auto state = hybrid_fft::simulate_observed_path<
            ModelPathPolicy
        >(row, model, path, variances, convolution, batch);
        batch.finalize(state, values);
    }

    template<typename TerminalRow, typename Scenario>
    __device__ static float evaluate(
        const TerminalRow& terminal_row,
        const typename ModelPathPolicy::PreparedModel& model,
        const Scenario& scenario,
        const Metadata& metadata,
        ::ai_factory::workbench::price_gradients::TimeConfiguration time,
        std::size_t path,
        const float* variances,
        hybrid_fft::FftPathConvolution convolution
    ) {
        static_assert(ModelPathPolicy::kNativeLogSpot);
        const auto& schedule = metadata.schedule;
        PricingRow<
            KernelPolicy, ModelPathPolicy, ProductPolicy,
            HybridSchedule
        > row{
            terminal_row.kernel, model, metadata.product, schedule,
            terminal_row.key, terminal_row.sqrt_time_step
        };
        auto handler = ProductPolicy::make_handler(metadata.product);
        ScaledRoughPathObserver<
            ModelPathPolicy, decltype(handler),
            ProductPolicy::kObservationCoordinate
        > observer{
            handler, metadata.spot_scale, metadata.log_scale
        };
        auto state = hybrid_fft::simulate_observed_path<ModelPathPolicy>(
            row, model, path, variances, convolution, observer
        );
        state.log_spot += metadata.log_scale;
        return ProductPolicy::template finalize<ModelPathPolicy>(
            metadata.product, state, handler
        );
    }
};

}  // namespace ai_factory::workbench::volterra::price_gradients
