# American call and put

Exercise for intrinsic value on the pricing grid, up to and including maturity. $D(0,\tau)$ discounts the exercise payment.

```math
V_0=\sup_{\tau\in\mathcal T}\mathbb E[D(0,\tau)\max\{s(S_\tau-K),0\}].
```

D(0,τ) discounts the exercise payment to issue. Here s = +1 for a call and −1 for a put. The exercise decision uses information available at that date. The implementation approximates American exercise on a grid ending at maturity. The exercise interval controls this approximation. See [least-squares pricing](../../longstaff_schwartz/README.md) and [sensitivity replays](../../longstaff_schwartz/price_gradients/README.md).

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $K/S_0$ | `strike` | Strike as a fraction of the issue spot. |
| $T$ | `maturity` | Maturity in business days (`maturity_years` in years). |
| $\Delta_{\mathrm{ex}}$ | `exercise_interval` | Business days between numerical exercise dates. |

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
