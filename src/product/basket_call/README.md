# Basket options

Apply a call or put to the equal-weight mean of the terminal asset performances.

```math
X_i=S_i(T)/S_i(0),\qquad A=\frac1d\sum_{i=1}^d X_i,\qquad \max\{s(A-K),0\}.
```

Here s = +1 for a call and −1 for a put. K is a dimensionless performance level. All names start at a performance of one.

## Dataset parameters

| Field | Meaning |
|---|---|
| `strike` | Dimensionless strike on the performance defined above. |
| `maturity` | Time from issue to maturity, in business days (252 per year). |

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
