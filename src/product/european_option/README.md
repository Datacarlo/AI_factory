# European call and put

Pay intrinsic value at maturity.

```math
\max\{s(S_T-K),0\}
```

Here s = +1 for a call and −1 for a put. The payment is due at maturity T.

With an issue spot of 100, a quoted `strike` of 0.95 fixes K at 95. A spot bump used to estimate delta still prices the contract struck at 95.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $K/S_0$ | `strike` | Strike as a fraction of the issue spot. |
| $T$ | `maturity` | Maturity in business days (`maturity_years` in years). |

### Fast-pricer inputs

`maturity_years` is expressed in years (business days divided by 252). When spot is a network input, pass `strike` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [closed_form_pricing_policy.cuh](closed_form_pricing_policy.cuh) — European payoff composition for models exposing discounted lognormal analytics.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
