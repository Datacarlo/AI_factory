# Basket down-and-out call

A call on the mean performance expires worthless if the monitored basket touches the lower barrier.

```math
A_t=\frac1d\sum_{i=1}^d\frac{S_i(t)}{S_i(0)},\qquad \mathbf1_{\{\min_j A_{t_j} \gt B\}}\max\{A_T-K,0\}.
```

The initial mean is one. Equality knocks out the call. Observe inception, the selected monitoring dates and expiry. Recipes specify the interval in business days or in simulation steps.

## Dataset parameters

| Field | Meaning |
|---|---|
| `strike` | Dimensionless strike on the performance defined above. |
| `lower_barrier` | Dimensionless lower barrier on that same mean. |
| `maturity` | Time from issue to maturity, in business days (252 per year). |
| `monitoring_interval_days` | Business days between basket observations, when the recipe uses days. |
| `monitoring_interval_steps` | Simulation steps between basket observations, when the recipe uses steps. |

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [dataset.hpp](dataset.hpp) — Host interface for loading parameter rows.
