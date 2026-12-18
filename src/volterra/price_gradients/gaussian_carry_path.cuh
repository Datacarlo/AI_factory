// Deterministic carry shifts for multiplicative Gaussian-Volterra spot dynamics.
#pragma once

#include <cuda_runtime.h>

namespace ai_factory::workbench::volterra::price_gradients {

// Volatility is independent of carry. Keep the central drift in the recurrence
// and apply the deterministic change only when the spot is observed.
template<typename PathPolicy>
struct GaussianCarryPath : PathPolicy {
    using Parameters = typename PathPolicy::Parameters;
    struct PreparedModel : PathPolicy::PreparedModel {
        float carry_per_step;
    };
    struct State : PathPolicy::State {
        unsigned step;
        float carry_per_step;
    };

    __device__ static float observation_carry(const PreparedModel& m) {
        return m.carry_per_step;
    }

    __device__ static PreparedModel prepare_scenario(
        Parameters model, const Parameters& central, float dt
    ) {
        const float shift = (model.risk_free_rate - central.risk_free_rate)
                          - (model.dividend_yield - central.dividend_yield);
        model.risk_free_rate = central.risk_free_rate;
        model.dividend_yield = central.dividend_yield;
        return {PathPolicy::prepare_model(model, dt), shift * dt};
    }

    __device__ static State initial_state(const PreparedModel& model) {
        return {PathPolicy::initial_state(model), 0U, model.carry_per_step};
    }

    __device__ static void advance(
        const PreparedModel& model, float driver, float driver_variance,
        float rough, float independent, State& state
    ) {
        PathPolicy::advance(model, driver, driver_variance, rough, independent, state);
        ++state.step;
    }

    __device__ static float log_spot(const State& state) {
        return fmaf(static_cast<float>(state.step), state.carry_per_step, state.log_spot);
    }

    __device__ static float spot(const State& state) {
        return expf(log_spot(state));
    }
};

}  // namespace ai_factory::workbench::volterra::price_gradients
