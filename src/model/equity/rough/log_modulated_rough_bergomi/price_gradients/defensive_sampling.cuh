// Defensive importance sampling for products exposed to large positive spots.
#pragma once

#include "model/equity/rough/log_modulated_rough_bergomi/price_gradients/gradient_path.cuh"
#include "volterra/price_gradients/gaussian_path_product_graph.cuh"

namespace ai_factory::workbench::model::equity::log_modulated_rough_bergomi::price_gradients {

// Conditional on the volatility path, only shift the orthogonal normals.
// One independent Philox bit selects a proposal for the entire path and all
// its CRN bumps. The original component bounds the likelihood weight by 2.
struct DefensivePath : GradientPath {
    struct State : GradientPath::State {
        float integrated_variance;
        float log_likelihood;
        bool shifted;

        __device__ float weight() const {
            const float e = expf(-fabsf(log_likelihood));
            return 2.0f * (log_likelihood > 0.0f ? e : 1.0f) / (1.0f + e);
        }
    };

    __device__ static State initial_state(
        const PreparedModel& model, philox::PhiloxKey key, std::size_t path
    ) {
        // Domain 0 contains the continuous normal stream. Reserve domain 1
        // for the mixture choice, independent of the number of time steps.
        const auto choice = philox::addressed_random_bits(key, path, 0U, 1U);
        return {GradientPath::initial_state(model), 0.0f, 0.0f, (choice.v0 & 1U) != 0U};
    }

    __device__ static void advance(
        const PreparedModel& model, float driver, float driver_variance,
        float rough, float independent, State& state
    ) {
        // Start near the stock-numeraire tilt and taper after 16 units of
        // integrated variance. Right endpoints bound the sum of squared shifts
        // by the integral of 256 / (256 + x^2) on [0, infinity), i.e. 8 pi.
        const float dv = state.variance * model.time_step;
        state.integrated_variance += dv;
        const float a = state.integrated_variance;
        const float shift = model.orthogonal_correlation * sqrtf(dv)
                          * (16.0f * rsqrtf(256.0f + a * a));
        const float z = state.shifted ? independent + shift : independent;
        state.log_likelihood = fmaf(shift, z - 0.5f * shift, state.log_likelihood);
        GradientPath::advance(model, driver, driver_variance, rough, z, state);
    }
};

// Apply the likelihood to each scenario before taking differences or moments.
template<typename Product>
struct WeightedPayoff : Product {
    template<typename Dynamics>
    __device__ static float finalize(
        const typename Product::PreparedProduct& product,
        const typename Dynamics::State& state,
        const typename Product::Handler& handler
    ) {
        return state.weight() * Product::template finalize<Dynamics>(product, state, handler);
    }
};

namespace vpg = ::ai_factory::workbench::volterra::price_gradients;
using ::ai_factory::workbench::price_gradients::SensitivityOrders;

template<typename Graph> struct DefensiveGraph;

template<typename M, typename P, typename Product, typename Schedule,
         SensitivityOrders Orders, std::size_t Capacity>
struct DefensiveGraph<vpg::GaussianPathProductNodeGraph<
    M, GradientPath, P, Product, Schedule, Orders, Capacity
>> : vpg::GaussianPathProductNodeGraph<
    M, DefensivePath, P, WeightedPayoff<Product>, Schedule, Orders, Capacity
> {};

}  // namespace ai_factory::workbench::model::equity::log_modulated_rough_bergomi::price_gradients
