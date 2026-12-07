# Gap options

One strike triggers payment. A second strike sets its amount.

```math
s(S_T-K_P)\,\mathbf 1_{\{s(S_T-K_H) \gt 0\}}.
```

Here s = +1 for a call and −1 for a put. The trigger uses K_H. The amount uses K_P. Equality at the trigger pays zero. A triggered payment can be negative.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Field | Meaning |
|---|---|
| `trigger_strike` | Ratio to the issue spot S₀. |
| `payoff_strike` | Ratio to the issue spot S₀. |
| `maturity` | Time from issue to maturity, in business days (252 per year). |

### Fast-pricer inputs

`maturity_years` is expressed in years (business days divided by 252). When spot is a network input, pass `trigger_strike`, `payoff_strike` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot.

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
