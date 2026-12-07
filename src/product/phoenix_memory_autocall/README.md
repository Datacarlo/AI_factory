# Phoenix memory autocall

Each missed coupon carries forward until the next qualifying fixing.

```math
C_j=(1+m_j)c\,\mathbf1_{\{S_{t_j}\ge B\}},\qquad R_T=\begin{cases}1&S_T\ge H,\\ S_T/S_{\mathrm{ref}}& S_T \lt H.\end{cases}
```

Fixings are at Δ, 2Δ, …, T. The period coupon is c = annual coupon rate × Δ in years. Principal is one. A, B and H are the autocall, coupon and protection levels. Each cash flow is discounted to its own date.

On each live fixing pay Cⱼ. Before maturity a spot at or above A also returns principal and ends the note. At maturity add R_T to the final coupon. The reference spot is fixed at issue.

The counter mⱼ is the number of consecutive missed coupons before fixing j. It starts at zero and resets after payment. Unpaid memory expires at maturity.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Field | Meaning |
|---|---|
| `maturity` | Time from issue to maturity, in business days (252 per year). |
| `observation_interval` | Business days between observation dates. |
| `autocall_barrier` | Ratio to the issue spot S₀. |
| `coupon_barrier` | Ratio to the issue spot S₀. |
| `protection_barrier` | Ratio to the issue spot S₀. |
| `annual_coupon_rate` | Annual coupon rate prorated over each observation interval. |

### Fast-pricer inputs

`maturity_years` and `observation_interval_years` are expressed in years (business days divided by 252). When spot is a network input, pass `autocall_barrier`, `coupon_barrier`, `protection_barrier` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot. For networks with a spot input, `reference_spot` is the spot fixed at issue.

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
