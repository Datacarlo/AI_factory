# Athena autocall

At the first qualifying fixing, return principal and the gain accumulated since issue.

```math
\text{Call at fixing }j:\quad 1+jc.\qquad\text{Surviving redemption at }T:\quad \begin{cases}1+nc&S_T\ge A,\\1&H\le S_T \lt A,\\S_T/S_{\mathrm{ref}}&\text{otherwise}.\end{cases}
```

Fixings are at Δ, 2Δ, …, T. The period coupon is c = annual coupon rate × Δ in years. Principal is one. A and H are the autocall and protection levels. The reference spot is fixed at issue. Each cash flow is discounted to its own date. The first fixing with spot at or above A ends the note.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Field | Meaning |
|---|---|
| `maturity` | Time from issue to maturity, in business days (252 per year). |
| `observation_interval` | Business days between observation dates. |
| `autocall_barrier` | Ratio to the issue spot S₀. |
| `protection_barrier` | Ratio to the issue spot S₀. |
| `annual_coupon_rate` | Annual gain rate accumulated until redemption. |

### Fast-pricer inputs

`maturity_years` and `observation_interval_years` are expressed in years (business days divided by 252). When spot is a network input, pass `autocall_barrier`, `protection_barrier` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot. For networks with a spot input, `reference_spot` is the spot fixed at issue.

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
