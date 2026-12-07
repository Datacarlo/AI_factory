# European swaptions

At $S$, the holder may enter the swap at the fixed rate $K$ agreed at issue. $A$ is the swap annuity and $F$ its forward par rate.

```math
A(t)=\sum_{T_i \gt t}\delta_iP(t,T_i),\quad F(t)=\frac{1-P(t,T_n)}{A(t)},\quad E(t)=N\max\{e\,A(t)(F(t)-K),0\}.
```

At an exercise date t, A(t) is the annuity of the remaining payments. A payer has e = +1 and a receiver e = −1. Resolve the fixed rate once at issue for the swap starting at the first exercise date S.

```math
K=\frac{P(0,S)-P(0,T_n)}{\sum_i\delta_iP(0,T_i)}+s_K.
```

The option has a single exercise at S. The catalogue uses regular payments with one accrual fraction per coupon. [Swaption pricing methods](../../fixed_income/README.md).

With an initial par rate of 3% and a quoted `strike` of 0.005, the payer has the right to pay a fixed rate of 3.5% on the underlying swap.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $N$ | `notional` | Contract notional. |
| $s_K$ | `strike` | Spread over the initial par swap rate (network input `strike_spread`). |
| $S$ | `exercise_time` | Exercise and swap start in business days (`exercise_time_years` in years). |
| $\Delta$ | `payment_interval` | Payment interval in business days (`payment_interval_years` in years). |
| $n$ | `payment_count` | Number of payments; `swap_duration_years` is $n\Delta$ in years. |
| $\delta_i$ | `accrual_fraction` | Contractual year fraction for each coupon. |

### Fast-pricer inputs

`exercise_time_years` and `payment_interval_years` are expressed in years (business days divided by 252). `swap_duration_years` is the payment count times the payment interval in years. The network takes the annualized strike spread as `strike_spread`.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
- [monte_carlo_pricing_policy.cuh](monte_carlo_pricing_policy.cuh) — Terminal European-swaption payoff over exact joint factor/integral simulation.
- [pricing_row.cuh](pricing_row.cuh) — Model/product/calendar preparation shared by analytic and Monte Carlo swaptions.
- [schedule.cuh](schedule.cuh) — Device-side schedule views shared by every European-swaption model.
