# Down and out option

A touch of the lower barrier extinguishes the terminal vanilla payoff.

```math
H=\{\min_j S_{t_j} \le B\},\qquad \mathbf1_{H^c}\max\{s(S_T-K),0\}.
```

Here s = +1 for a call and −1 for a put. H is a monitored touch, including equality. The observation grid includes inception and maturity.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Field | Meaning |
|---|---|
| `strike` | Ratio to the issue spot S₀. |
| `barrier` | Ratio to the issue spot S₀. |
| `maturity` | Time from issue to maturity, in business days (252 per year). |

### Fast-pricer inputs

`maturity_years` is expressed in years (business days divided by 252). When spot is a network input, pass `strike`, `barrier` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot.

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
