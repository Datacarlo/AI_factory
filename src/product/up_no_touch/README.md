# Up no-touch

Pay cash at maturity if every monitored spot stays strictly below the upper barrier.

```math
C\,\mathbf1_{\{\max_j S_{t_j} \lt B\}}.
```

C is paid at maturity. Equality counts as a touch. The observation grid includes inception and maturity.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Field | Meaning |
|---|---|
| `barrier` | Ratio to the issue spot S₀. |
| `cash_payoff` | Cash amount paid at maturity without a touch. |
| `maturity` | Time from issue to maturity, in business days (252 per year). |

### Fast-pricer inputs

`maturity_years` is expressed in years (business days divided by 252). When spot is a network input, pass `barrier` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot.

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
