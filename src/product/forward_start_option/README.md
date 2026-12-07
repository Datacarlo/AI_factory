# Forward-start options

Set the strike from the spot observed at reset. Settle the option at maturity.

```math
K=mS_R,\qquad \max\{s(S_T-K),0\}.
```

Here s = +1 for a call and −1 for a put. The strike is fixed at reset R on each path. The payoff is in spot units.

## Dataset parameters

| Field | Meaning |
|---|---|
| `moneyness` | Strike multiplier applied to the reset spot. |
| `reset_time` | Business day when the floating strike is fixed. |
| `maturity` | Time from issue to maturity, in business days (252 per year). |

### Fast-pricer inputs

`reset_time_years` and `maturity_years` are expressed in years (business days divided by 252).

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
