# Co-terminal Bermudan swaptions

At each exercise date, enter the remaining swap for $E(t)$ or continue. $A$ and $F$ are its remaining annuity and par rate. The fixed rate $K$ is set at issue.

```math
A(t)=\sum_{T_i \gt t}\delta_iP(t,T_i),\quad F(t)=\frac{1-P(t,T_n)}{A(t)},\quad E(t)=N\max\{e\,A(t)(F(t)-K),0\}.
```

At an exercise date t, A(t) is the annuity of the remaining payments. A payer has e = +1 and a receiver e = −1. Resolve the fixed rate once at issue for the swap starting at the first exercise date S.

```math
K=\frac{P(0,S)-P(0,T_n)}{\sum_i\delta_iP(0,T_i)}+s_K.
```

For example, a 3% initial par swap rate and a quoted `strike` of 0.005 give a fixed swap rate of 3.5%. That rate applies at every exercise date.

Exercise dates start at S, spaced by the payment interval. Later exercise leaves fewer coupons and the same final maturity. The holder chooses between E(t) and continuation. [Exercise replay](../../longstaff_schwartz/price_gradients/README.md).

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $N$ | `notional` | Contract notional. |
| $s_K$ | `strike` | Spread over the initial par swap rate (network input `strike_spread`). |
| $\delta_i$ | `accrual_fraction` | Contractual year fraction for each coupon. |
| $S$ | `first_exercise_time` | First exercise in business days (`first_exercise_time_years` in years). |
| $\Delta$ | `payment_interval` | Payment interval in business days (`payment_interval_years` in years). |
| $n$ | `payment_count` | Number of payments; `swap_duration_years` is $n\Delta$ in years. |
| $m$ | `exercise_count` | Number of exercise dates; `exercise_horizon_years` is $(m-1)\Delta$ in years. |

### Fast-pricer inputs

`first_exercise_time_years` and `payment_interval_years` are expressed in years (business days divided by 252). `swap_duration_years` is the payment count times the payment interval in years. The network takes the annualized strike spread as `strike_spread`. `exercise_horizon_years` runs from the first to the last exercise date, spanning one fewer payment interval than the number of exercise dates.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
- [schedule.cuh](schedule.cuh) — Find the fixed-leg payments remaining at each exercise date.
- [terminal_forward_pricing_policy.cuh](terminal_forward_pricing_policy.cuh) — Last-exercise numeraire adapter for the shared Bermudan payoff and LSM engine.
