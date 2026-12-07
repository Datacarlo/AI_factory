# American call and put

The holder can exercise for intrinsic value or continue. The price is the largest expected discounted payoff over admissible exercise times τ.

```math
V_0=\sup_{\tau\in\mathcal T}\mathbb E[D(0,\tau)\max\{s(S_\tau-K),0\}].
```

D(0,τ) discounts the exercise payment to issue. Here s = +1 for a call and −1 for a put. The exercise decision uses information available at that date. The implementation approximates American exercise on a grid ending at maturity. The exercise interval controls this approximation. See [least-squares pricing](../../longstaff_schwartz/README.md) and [sensitivity replays](../../longstaff_schwartz/price_gradients/README.md).

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Field | Meaning |
|---|---|
| `strike` | Ratio to the issue spot S₀. |
| `maturity` | Time from issue to maturity, in business days (252 per year). |
| `exercise_interval` | Business days between exercise dates. |

### Fast-pricer inputs

`maturity_years` is expressed in years (business days divided by 252). The exercise interval sets the numerical mesh and is omitted from the network inputs. When spot is a network input, pass `strike` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [continuation_state.cuh](continuation_state.cuh) — Compact SoA continuation-state projections for American equity options.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
- [frozen_exercise_value.cuh](frozen_exercise_value.cuh) — Shared FP32 payoff order for centered frozen-exercise sensitivities.
- [price_delta_policy.cuh](price_delta_policy.cuh) — American spot delta: unchanged central regression, frozen exercise, paired payoffs.
