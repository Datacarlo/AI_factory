# Range accrual

Count the fixing dates on which the spot performance stays inside the contractual range.

```math
1+c\Delta\sum_{j=1}^{n}\mathbf1_{\{L\le S_{t_j}/S_0\le U\}}.
```

The interval Δ is in years. Dates run from Δ through T = nΔ. Both bounds apply directly to the observed return ratio. Principal and accrued coupons are paid together at maturity.

## Dataset parameters

| Field | Meaning |
|---|---|
| `maturity` | Time from issue to maturity, in business days (252 per year). |
| `observation_interval` | Business days between consecutive spot observations. |
| `lower_barrier` | Lower normalized spot observation bound. |
| `upper_barrier` | Upper normalized spot observation bound. |
| `coupon_rate` | Annualized coupon rate accrued in range. |

### Fast-pricer inputs

`maturity_years` and `observation_interval_years` are expressed in years (business days divided by 252).

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
