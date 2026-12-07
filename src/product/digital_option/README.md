# Cash-or-nothing options

Pay the fixed cash amount at maturity if the strike condition holds.

```math
C\,\mathbf 1_{\{s(S_T-K) \gt 0\}}.
```

Here s = +1 for a call and −1 for a put. C is the cash amount paid at maturity. Equality pays zero.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $K/S_0$ | `strike` | Strike as a fraction of the issue spot. |
| $T$ | `maturity` | Maturity in business days (`maturity_years` in years). |
| $C$ | `cash_payoff` | Cash payment at maturity. |

### Fast-pricer inputs

`maturity_years` is expressed in years (business days divided by 252). When spot is a network input, pass `strike` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
