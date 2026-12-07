# Range accrual

At maturity, repay principal plus the coupons earned at fixings inside the range. The first fixing is one interval after issue.

```math
1+c\Delta\sum_{j=1}^{n}\mathbf1_{\{L\le S_{t_j}/S_0\le U\}}.
```

The interval Δ is in years. Dates run from Δ through T = nΔ. Both bounds apply directly to the observed return ratio. Principal and accrued coupons are paid together at maturity.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $T$ | `maturity` | Maturity in business days (`maturity_years` in years). |
| $\Delta$ | `observation_interval` | Fixing interval in business days (`observation_interval_years` in years). |
| $L$ | `lower_barrier` | Lower bound on spot performance. |
| $U$ | `upper_barrier` | Upper bound on spot performance. |
| $c$ | `coupon_rate` | Annual coupon rate. |

### Fast-pricer inputs

`maturity_years` and `observation_interval_years` are expressed in years (business days divided by 252).

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
