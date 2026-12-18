// Integrate the independent Gaussian component of terminal log spot.
#pragma once

#include "closed_form/lognormal_option.cuh"
#include "compensated_sum.cuh"
#include "model/equity/rough/log_modulated_rough_bergomi/price_gradients/gradient_path.cuh"
#include "product/asset_or_nothing_option/pricing_policy.cuh"
#include "product/digital_option/pricing_policy.cuh"
#include "product/european_option/price_gradients/monte_carlo_policy.cuh"
#include "product/gap_option/pricing_policy.cuh"
#include "product/straddle/pricing_policy.cuh"
#include "volterra/price_gradients/gaussian_path_product_graph.cuh"

namespace ai_factory::workbench::model::equity::log_modulated_rough_bergomi::price_gradients {

// Conditional on W and the singular-cell innovations, S_T is lognormal.
// Its mean uses the correlated stochastic integral and its variance correction.
// The third Philox normal stays in the stream so every W is unchanged.
struct ConditionalPath : PathPolicy {
    struct State {
        float log_spot;
        float variance;
        CompensatedFloatSum log_return;
        CompensatedFloatSum residual_variance;
        unsigned step;
        float carry_per_step;
    };

    // The conditional forward uses the full drift once at maturity.
    __device__ static float observation_carry(const PreparedModel& m) {
        return m.drift_time_step;
    }

    __device__ static State initial_state(const PreparedModel& m) {
        return {m.initial_log_spot, m.initial_variance, {}, {}, 0U, m.drift_time_step};
    }

    __device__ static void advance(
        const PreparedModel& m, float driver, float driver_variance,
        float rough, float, State& state
    ) {
        const float dv = state.variance * m.time_step;
        const float loading = m.rho * sqrtf(dv);
        state.log_return.add(loading * fmaf(-0.5f, loading, rough));
        state.residual_variance.add(m.orthogonal_correlation * m.orthogonal_correlation * dv);
        ++state.step;
        state.variance = map_volatility(m, driver, driver_variance);
    }

    // The path graph applies each scenario's spot scale to this initial level.
    __device__ static float log_spot(const State& state) { return state.log_spot; }
    __device__ static float log_forward(const State& state) {
        return state.log_spot + fmaf(static_cast<float>(state.step),
                                    state.carry_per_step, state.log_return.value());
    }
    __device__ static float spot(const State& state) { return expf(log_forward(state)); }
};

template<typename Product>
struct ConditionalPayoff : Product {
    template<typename Dynamics>
    __device__ static float finalize(
        const typename Product::PreparedProduct& p, const typename Dynamics::State& s,
        const typename Product::Handler& handler
    ) {
        const float sigma = sqrtf(s.residual_variance.value());
        if (sigma <= 1.e-7f)
            return Product::template finalize<Dynamics>(p, s, handler);
        const float trigger = [&] {
            if constexpr (requires { p.trigger_strike; }) return p.trigger_strike;
            else return p.strike;
        }();
        // Work in forward units. A gap option has a different payment strike.
        const auto v = prepare_discounted_lognormal_option_values(
            {Dynamics::log_forward(s), 0.f, 1.f}, sigma, trigger);
        if constexpr (std::is_same_v<Product, product::StraddlePathPolicy>) {
            return p.discount * (discounted_lognormal_option_price(v, 1.f)
                               + discounted_lognormal_option_price(v, -1.f));
        } else {
            return conditional(Product{}, p, v);
        }
    }

    template<template<OptionSide> class Payoff, OptionSide Side>
    __device__ static float conditional(
        Payoff<Side>, const typename Product::PreparedProduct& p,
        const DiscountedLognormalOptionValues& v
    ) {
        constexpr float sign = Side == OptionSide::call ? 1.f : -1.f;
        if constexpr (std::is_same_v<Product, product::DigitalOptionPathPolicy<Side>>) {
            return p.discounted_cash_payoff * normal_cdf(sign * v.d2);
        } else if constexpr (std::is_same_v<Product, product::AssetOrNothingOptionPathPolicy<Side>>) {
            return p.discount * v.discounted_underlying * normal_cdf(sign * v.d1);
        } else if constexpr (std::is_same_v<Product, product::GapOptionPathPolicy<Side>>) {
            return p.discount * sign * (v.discounted_underlying * normal_cdf(sign * v.d1)
                                      - p.payoff_strike * normal_cdf(sign * v.d2));
        } else {
            static_assert(std::is_same_v<Product, product::EuropeanOptionGradientPathPolicy<Side>>);
            return p.discount * discounted_lognormal_option_price(v, sign);
        }
    }
};

template<typename Graph> struct ConditionalGraph;
template<typename M, typename P, typename Product,
         ::ai_factory::workbench::price_gradients::SensitivityOrders Orders, std::size_t Capacity>
struct ConditionalGraph<volterra::price_gradients::GaussianTerminalProductNodeGraph<
    M, GradientPath, P, Product, Orders, Capacity
>> : volterra::price_gradients::GaussianPathProductNodeGraph<
    M, ConditionalPath, P, ConditionalPayoff<Product>, volterra::TerminalHybridSchedule,
    Orders, Capacity
> {};

}  // namespace ai_factory::workbench::model::equity::log_modulated_rough_bergomi::price_gradients
