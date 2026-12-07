# Athena autocall

At the first fixing with spot at or above $A$, repay principal plus accrued coupons. Otherwise apply the maturity redemption below. $S_{\mathrm{ref}}$ is the issue spot.

```math
\text{Call at fixing }j:\quad 1+jc.\qquad\text{Surviving redemption at }T:\quad \begin{cases}1+nc&S_T\ge A,\\1&H\le S_T \lt A,\\S_T/S_{\mathrm{ref}}&\text{otherwise}.\end{cases}
```

Fixings are at Δ, 2Δ, …, T. The period coupon is c = annual coupon rate × Δ in years. Principal is one. A and H are the autocall and protection levels. The reference spot is fixed at issue. Each cash flow is discounted to its own date. The first fixing with spot at or above A ends the note.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $T$ | `maturity` | Maturity in business days (`maturity_years` in years). |
| $\Delta$ | `observation_interval` | Fixing interval in business days (`observation_interval_years` in years). |
| $A/S_{\mathrm{ref}}$ | `autocall_barrier` | Early redemption level relative to the issue spot. |
| $H/S_{\mathrm{ref}}$ | `protection_barrier` | Capital protection level relative to the issue spot. |
| $c/\Delta$ | `annual_coupon_rate` | Annual coupon rate; $c$ is the coupon per fixing. |

### Fast-pricer inputs

`maturity_years` and `observation_interval_years` are expressed in years (business days divided by 252). When spot is a network input, pass `autocall_barrier`, `protection_barrier` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot. For networks with a spot input, `reference_spot` is the spot fixed at issue.

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
