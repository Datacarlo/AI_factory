// Discounted lognormal bond-option expression shared by Gaussian models.
#pragma once

#include "closed_form/lognormal_option.cuh"

#include <cuda_runtime.h>

namespace ai_factory::workbench::fixed_income {

struct GaussianBondOptionDiscountContext {
    float expiry_log_bond;
    float expiry_bond;
};

// Price a call (+1) or put (-1) from discounted bond levels and total sigma.
__device__ __forceinline__ float discounted_lognormal_bond_option_price(
    const GaussianBondOptionDiscountContext& context,
    float underlying_log_bond,
    float total_volatility,
    float strike,
    float option_sign
) {
    return ::ai_factory::workbench::discounted_lognormal_option_price(
        {
            underlying_log_bond,
            context.expiry_log_bond,
            context.expiry_bond,
        },
        total_volatility,
        strike,
        option_sign
    );
}

// G2 and G2++ share the same small-volatility Black formula. Keep the
// historical expression available to reproduce the original datasets.
__device__ __forceinline__ float g2_bond_option_price(
    const GaussianBondOptionDiscountContext& context,
    float underlying_log_bond,
    float total_volatility,
    float strike,
    float option_sign
) {
#if defined(AI_FACTORY_STABLE_G2_OPTION)
    // Write the price as intrinsic plus the OTM value. Approximate the
    // normal probability over [d2, d1] by its even midpoint expansion.
    if (total_volatility > 1.e-7f && total_volatility < 0.125f) {
        const float u = expf(underlying_log_bond);
        const float k = strike * context.expiry_bond;
        const float m = underlying_log_bond - context.expiry_log_bond - logf(strike);
        const float x = m / total_volatility;
        const float intrinsic = fmaxf(0.f, option_sign * k * expm1f(m));
        if (fabsf(x) > 9.f) return intrinsic;
        const float x2 = x * x;
        const float v2 = total_volatility * total_volatility;
        const float interval = 0.3989422804014327f * expf(-0.5f * x2) * total_volatility *
            (1.f + v2 * ((x2 - 1.f) / 24.f + v2 * ((x2*x2 - 6.f*x2 + 3.f) / 1920.f
            + v2 * (x2*x2*x2 - 15.f*x2*x2 + 45.f*x2 - 15.f) / 322560.f)));
        const float tail = normal_cdf(-fabsf(x) - copysignf(0.5f * total_volatility, -m));
        return intrinsic + fmaxf(0.f, u * interval - k * fabsf(expm1f(m)) * tail);
    }
#endif
    return discounted_lognormal_bond_option_price(
        context, underlying_log_bond, total_volatility, strike, option_sign
    );
}

}  // namespace ai_factory::workbench::fixed_income
