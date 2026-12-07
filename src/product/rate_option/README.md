# Caplets and floorlets

The rate observed at fixing determines a single payment at the end of the accrual period.

```math
L=\frac{1/P(F,U)-1}{\delta},\quad K=\frac{P(0,F)/P(0,U)-1}{\delta}+s_K,\quad N\delta\max\{e(L-K),0\}.
```

Fix at F and pay at U. The simple accrual fraction δ is the contractual accrual period divided by 252. The direction e is +1 for a caplet and −1 for a floorlet. The quoted strike s_K is an annual rate spread. [Bond-option pricing identity](../../fixed_income/README.md).

If the initial forward is 3% and the quoted `strike` is 0.005, the caplet pays on the part of the fixing rate above 3.5%.

## Dataset parameters

| Field | Meaning |
|---|---|
| `notional` | Normalized contract notional. |
| `strike` | Annualized decimal spread from the initial simple forward rate. A spread of 0.005 means +50 bp. |
| `fixing_time` | Forward-rate fixing time T1 in business days. |
| `payment_time` | Cashflow payment time T2 in business days. |
| `accrual_period` | Business days in the interval [T1, T2]. |

### Fast-pricer inputs

`fixing_time_years` and `payment_time_years` are expressed in years (business days divided by 252). The accrual period is the difference between the payment and fixing times. The network input `strike` is the spread over the initial forward rate.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
