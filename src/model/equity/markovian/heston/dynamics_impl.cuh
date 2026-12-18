// Reusable Heston QE-M preparation and path simulation implementation.
#pragma once

#include "model/equity/markovian/heston/dynamics.cuh"

#include "philox/distributions.cuh"
#include "probability/normal_distribution.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace ai_factory::workbench::model::equity::heston {

// ==================== Model-specific implementation =======================

namespace {

constexpr float kQePsiCritical = 1.5f;
constexpr float kGamma1 = 0.5f;
constexpr float kGamma2 = 0.5f;

}  // namespace

// ======================== Common equity dynamics =========================

// Prepare the coefficients defining one transition of duration delta_t
// under the supplied model parameters.
__device__ __forceinline__ PreparedModel prepare_model(
    const ModelParameters& parameters,
    float delta_t
) {
    const float kappa = parameters.kappa;
    const float theta = parameters.theta;
    const float gamma = parameters.gamma;
    const float rho = parameters.rho;
    const float one_minus_exp = -expm1f(-kappa * delta_t);
    const float variance_decay = 1.0f - one_minus_exp;
    const float gamma2 = gamma * gamma;
    const float drift_dt = fmaf(
        parameters.risk_free_rate - parameters.dividend_yield,
        delta_t,
        0.0f
    );
    const float kappa_rho_over_gamma = kappa * rho / gamma;
    const float rho_over_gamma = rho / gamma;
    const float k2 = fmaf(
        kGamma2 * delta_t,
        kappa_rho_over_gamma - 0.5f,
        rho_over_gamma
    );
    const float k4 = kGamma2 * delta_t * (1.0f - rho * rho);

    return {
        logf(parameters.spot),
        parameters.initial_variance,
        theta,
        variance_decay,
        gamma2 * variance_decay * one_minus_exp / kappa,
        theta * gamma2 * one_minus_exp * one_minus_exp / (2.0f * kappa),
        drift_dt,
        drift_dt - rho * kappa * theta * delta_t / gamma,
        kGamma1 * delta_t * (kappa_rho_over_gamma - 0.5f)
            - rho_over_gamma,
        k2,
        kGamma1 * delta_t * (1.0f - rho * rho),
        k4,
        k2 + 0.5f * k4,
        rho,
        sqrtf(fmaxf(1.0f - rho * rho, 0.0f)),
    };
}

// Construct the time-zero state stored in the prepared QE parameters.
__device__ __forceinline__ State initial_state(
    const PreparedModel& prepared_model
) {
    return {prepared_model.initial_log_spot, prepared_model.initial_variance};
}

// Apply one variance and log-spot update with the QE-M martingale correction.
template<bool CorrelatedVariance>
__device__ __forceinline__ void one_step_transition_impl(
    const PreparedModel& prepared_model,
    float variance_normal,
    float variance_uniform,
    float stock_normal,
    State& state
) {
    const float previous_variance = fmaxf(state.variance, 0.0f);
    const float conditional_mean = fmaf(
        previous_variance - prepared_model.theta,
        prepared_model.variance_decay,
        prepared_model.theta
    );
    const float conditional_variance = fmaf(
        previous_variance,
        prepared_model.variance_linear_scale,
        prepared_model.variance_constant_scale
    );

    float next_variance = 0.0f;
    float log_moment = 0.0f;
    bool martingale_valid = true;
    bool moment_includes_next_variance = false;

    if (conditional_mean > 0.0f && conditional_variance > 0.0f) {
        const float psi = conditional_variance
                        / (conditional_mean * conditional_mean);
        // Use the quadratic Gaussian branch for low conditional variance.
        if (psi <= kQePsiCritical) {
            const float inverse_psi = 1.0f / psi;
            const float root_term =
                fmaxf(2.0f * inverse_psi - 1.0f, 0.0f);
            const float b2 =
                root_term + sqrtf(2.0f * inverse_psi * root_term);
            const float b = sqrtf(b2);
            const float a = conditional_mean / (1.0f + b2);
            const float shifted = b + variance_normal;
            next_variance = a * shifted * shifted;

            const float denominator = fmaf(
                -2.0f * prepared_model.martingale_a, a, 1.0f
            );
            if (denominator > 0.0f) {
#if defined(AI_FACTORY_STABLE_MARTINGALE)
                // Evaluate log M - k2 * V_next directly. log1p retains the
                // small term even when the denominator rounds to one.
                moment_includes_next_variance = true;
                const float A = prepared_model.martingale_a;
                const float delta = -2.0f * A * a;
                log_moment = (A * b2 * a) * (-delta / denominator)
                           + A * fmaf(b2, a, -next_variance)
                           + 0.5f * prepared_model.k4 * next_variance
                           - 0.5f * log1pf(delta);
#else
                log_moment = prepared_model.martingale_a * b2 * a / denominator
                             - 0.5f * logf(denominator);
#endif
            } else {
                martingale_valid = false;
            }
        } else {
            // Use the mass-at-zero exponential branch for high variance.
            if constexpr (CorrelatedVariance) {
                // U = Phi(Z_variance): keep the Gaussian copula supplied by
                // the multi-asset correlation matrix, including at V = 0.
                // Evaluate the inverse exponential in log-tail coordinates
                // instead of forming 1 - Phi(Z) or 1 - p in FP32.
                const float positive_probability = 2.0f / (psi + 1.0f);
                const float log_positive_probability =
                    0.69314718055994530942f - log1pf(psi);
                const float log_tail = normal_log_survival(variance_normal);
                const float beta = positive_probability / conditional_mean;
                next_variance = log_tail >= log_positive_probability
                    ? 0.0f : (log_positive_probability - log_tail) / beta;
                if (prepared_model.martingale_a < beta) {
                    log_moment = log1pf(positive_probability
                        * prepared_model.martingale_a
                        / (beta - prepared_model.martingale_a));
                } else {
                    martingale_valid = false;
                }
            } else {
                const float probability_zero = (psi - 1.0f) / (psi + 1.0f);
                const float beta =
                    (1.0f - probability_zero) / conditional_mean;
                next_variance = variance_uniform <= probability_zero
                    ? 0.0f
                    : logf((1.0f - probability_zero) / (1.0f - variance_uniform))
                          / beta;

                if (prepared_model.martingale_a < beta) {
                    const float moment =
                        probability_zero
                        + beta * (1.0f - probability_zero)
                              / (beta - prepared_model.martingale_a);
                    martingale_valid = moment > 0.0f;
                    if (martingale_valid) log_moment = logf(moment);
                } else {
                    martingale_valid = false;
                }
            }
        }
    }

    const float variance_integral_proxy = fmaxf(
        fmaf(prepared_model.k3, previous_variance, prepared_model.k4 * next_variance),
        0.0f
    );
    const float diffusion_scale = sqrtf(variance_integral_proxy);
    // Apply QE-M when valid, otherwise use the stable QE fallback.
    if (martingale_valid) {
        float increment = fmaf(
            -0.5f * prepared_model.k3,
            previous_variance,
            prepared_model.drift_dt - log_moment
        );
        if (!moment_includes_next_variance)
            increment = fmaf(prepared_model.k2, next_variance, increment);
        // Preserve the native contraction independently of surrounding scenarios.
        state.log_spot += fmaf(diffusion_scale, stock_normal, increment);
    } else {
        float increment = fmaf(
            prepared_model.k1, previous_variance, prepared_model.k0
        );
        increment = fmaf(prepared_model.k2, next_variance, increment);
        // Preserve the native contraction independently of surrounding scenarios.
        state.log_spot += fmaf(diffusion_scale, stock_normal, increment);
    }
    state.variance = next_variance;
}

// Preserve the historical single-asset QE-M transition and random mapping.
__device__ __forceinline__ void one_step_transition(
    const PreparedModel& prepared_model, float variance_normal,
    float variance_uniform, float stock_normal, State& state
) {
    one_step_transition_impl<false>(prepared_model, variance_normal,
        variance_uniform, stock_normal, state);
}

// The multi-asset adapter receives normals already correlated by the pack.
__device__ __forceinline__ void correlated_one_step_transition(
    const PreparedModel& prepared_model, float variance_normal,
    float stock_normal, State& state
) {
    one_step_transition_impl<true>(prepared_model, variance_normal,
        0.0f, stock_normal, state);
}

// ==================== Model-specific implementation =======================

namespace {

// Draw the three variates consumed by one fused QE-M prepared_transition.
__device__ __forceinline__ void simulate_one_step(
    const PreparedModel& prepared_model,
    philox::UniformSequence& uniforms,
    philox::NormalPairCache& normal_cache,
    State& state
) {
    const float variance_normal = philox::next_normal(
        uniforms, normal_cache
    );
    const float stock_normal = philox::next_normal(
        uniforms, normal_cache
    );
    const float variance_uniform = uniforms.next();
    one_step_transition(
        prepared_model,
        variance_normal,
        variance_uniform,
        stock_normal,
        state
    );
}

}  // namespace

// ======================== Common equity dynamics =========================

// Generate all random variates for one path and return its terminal state.
__device__ __forceinline__ DynamicsPolicy::PreparedDynamics
DynamicsPolicy::prepare_dynamics(
    const Parameters& parameters,
    float delta_t
) {
    return heston::prepare_model(parameters, delta_t);
}

__device__ __forceinline__ DynamicsPolicy::State
DynamicsPolicy::initial_state(const PreparedDynamics& dynamics) {
    return heston::initial_state(dynamics);
}

__device__ __forceinline__ void DynamicsPolicy::simulate_one_step(
    const PreparedDynamics& dynamics,
    RandomContext& random,
    State& state
) {
    heston::simulate_one_step(
        dynamics,
        random.uniforms,
        random.normals,
        state
    );
}

template<typename AuxiliaryRandom>
__device__ __forceinline__ void DynamicsPolicy::one_step_transition(
    const PreparedDynamics& dynamics,
    BrownianStep brownian,
    AuxiliaryRandom&,
    State& state
) {
    const float residual = dynamics.correlation_residual > 0.0f
        ? (brownian.spot - dynamics.rho * brownian.variance)
            / dynamics.correlation_residual
        : 0.0f;
    heston::correlated_one_step_transition(
        dynamics, brownian.variance, residual, state
    );
}

__device__ __forceinline__ void DynamicsPolicy::advance(
    const PreparedDynamics& dynamics,
    std::uint32_t step_count,
    RandomContext& random,
    State& state
) {
    for (std::uint32_t step = 0U; step < step_count; ++step) {
        DynamicsPolicy::simulate_one_step(dynamics, random, state);
    }
}

__device__ __forceinline__ float DynamicsPolicy::spot(const State& state) {
    return expf(state.log_spot);
}

__device__ __forceinline__ float DynamicsPolicy::log_spot(
    const State& state
) {
    return state.log_spot;
}

}  // namespace ai_factory::workbench::model::equity::heston
