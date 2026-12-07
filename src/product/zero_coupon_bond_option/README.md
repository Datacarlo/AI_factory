# Zero-coupon bond calls and puts

At option expiry, compare the price of the underlying zero-coupon bond with its fixed strike.

```math
K=q_K\frac{P(0,U)}{P(0,T)},\qquad N\max\{s(P(T,U)-K),0\}.
```

Here s = +1 for a call and −1 for a put. The underlying bond pays one at U. The option pays at the earlier date T. [Bond-option formulas](../../fixed_income/README.md).

## Dataset parameters

| Field | Meaning |
|---|---|
| `notional` | Normalized contract notional. |
| `strike` | Dimensionless strike ratio to P(0,U)/P(0,T). |
| `option_expiry` | Option expiry T in business days. |
| `bond_maturity` | Underlying bond maturity U > T in business days. |

### Fast-pricer inputs

`option_expiry_years` and `bond_maturity_years` are expressed in years (business days divided by 252).

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
