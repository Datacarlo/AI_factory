# Down and out option

A monitored touch extinguishes the terminal payoff. Monitoring includes inception and maturity.

```math
H=\{\min_j S_{t_j} \le B\},\qquad \mathbf1_{H^c}\max\{s(S_T-K),0\}.
```

Here s = +1 for a call and −1 for a put. H is a monitored touch, including equality. The observation grid includes inception and maturity.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $K/S_0$ | `strike` | Strike as a fraction of the issue spot. |
| $B/S_0$ | `barrier` | Barrier as a fraction of the issue spot. |
| $T$ | `maturity` | Maturity in business days (`maturity_years` in years). |

### Fast-pricer inputs

`maturity_years` is expressed in years (business days divided by 252). When spot is a network input, pass `strike`, `barrier` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot.

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
