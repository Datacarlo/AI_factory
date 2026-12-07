# Caplets and floorlets

Fix the simple forward rate at $F$ and pay at $U$.

```math
L=\frac{1/P(F,U)-1}{\delta},\quad K=\frac{P(0,F)/P(0,U)-1}{\delta}+s_K,\quad N\delta\max\{e(L-K),0\}.
```

Fix at F and pay at U. The simple accrual fraction δ is the contractual accrual period divided by 252. The direction e is +1 for a caplet and −1 for a floorlet. The quoted strike s_K is an annual rate spread. [Bond-option pricing identity](../../fixed_income/README.md).

If the initial forward is 3% and the quoted `strike` is 0.005, the caplet pays on the part of the fixing rate above 3.5%.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $N$ | `notional` | Contract notional. |
| $s_K$ | `strike` | Spread over the initial simple forward rate. |
| $F$ | `fixing_time` | Fixing date in business days (`fixing_time_years` in years). |
| $U$ | `payment_time` | Payment date in business days (`payment_time_years` in years). |
| $252\delta$ | `accrual_period` | Business days from fixing to payment; $\delta$ is the year fraction. |

### Fast-pricer inputs

`fixing_time_years` and `payment_time_years` are expressed in years (business days divided by 252). The accrual period is the difference between the payment and fixing times. The network input `strike` is the spread over the initial forward rate.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
