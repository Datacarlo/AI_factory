# Cash-or-nothing options

Pay a fixed cash amount at maturity if the terminal spot satisfies the strike condition.

```math
C\,\mathbf 1_{\{s(S_T-K) \gt 0\}}.
```

Here s = +1 for a call and −1 for a put. C is the cash amount paid at maturity. Equality pays zero.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Field | Meaning |
|---|---|
| `strike` | Ratio to the issue spot S₀. |
| `maturity` | Time from issue to maturity, in business days (252 per year). |
| `cash_payoff` | Cash amount paid when the side-oriented trigger is met. |

### Fast-pricer inputs

`maturity_years` is expressed in years (business days divided by 252). When spot is a network input, pass `strike` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
