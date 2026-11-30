# Bond and swap pricing

Write P(t,U) for the value at t of one unit paid at U. Each short-rate model supplies its own conditional bond formula. In a one-factor affine model it has the form A(t,U) exp(−B(t,U) x). The [model guides](../model/fixed_income/README.md) give the coefficients.

## Forwards, swaps and strike quotes

For accrual δ from S to T, the simple forward rate is (P(t,S)/P(t,T) − 1)/δ. For a swap with payments at Tᵢ, its annuity is A = Σ δᵢ P(t,Tᵢ). Its par rate is (P(t,S) − P(t,Tₙ))/A.

Caplet and floorlet strikes add a spread to the initial forward rate. A swaption adds a spread to the initial par rate of its underlying swap. A co-terminal Bermudan uses the first exercise date as the reference. A bond option’s strike is a ratio of the initial forward bond price. A bond barrier is a ratio of the initial spot bond price. See [quote resolution](quote_resolution.cuh).

## Bond options and caplets

For a Gaussian model, let F = P(0,U)/P(0,T) and v be the standard deviation of the log forward bond price to option expiry T. The unit bond call is P(0,T)[F Φ(d₁) − K Φ(d₂)], with d₁ = log(F/K)/v + v/2 and d₂ = d₁ − v. Put–call parity gives the put. In CIR, let x be the exercise threshold solving P(T,U;x) = K. The call equals P(0,U) Prᵁ(r(T) < x) − K P(0,T) Prᵀ(r(T) < x). The superscript identifies the bond used as numeraire. The [CIR implementation](../model/fixed_income/cir/analytics_impl.cuh) computes the two probabilities from noncentral chi-square laws. The [CIR bond coefficients](../model/fixed_income/cir/README.md) give the exercise threshold.

For a caplet resetting at S and paying at T, put c = 1 + δK. With unit notional and c > 0, the caplet equals c bond puts expiring at S with maturity T and strike 1/c. A floorlet uses bond calls.

## European swaptions

In a one-factor model with a monotone fixed-leg bond portfolio, find the exercise-boundary state x such that Σ cᵢ P(S,Tᵢ;x) = 1. The coefficients include the final principal. Each P(S,Tᵢ;x) is then the strike of a component bond option. A payer is a weighted sum of puts and a receiver a weighted sum of calls. This is the [Jamshidian decomposition](jamshidian.cuh). [Jamshidian (1989)](https://doi.org/10.1111/j.1540-6261.1989.tb02413.x)

The two-factor G2 and G2++ implementations price European swaptions by terminal Monte Carlo. Bermudans use [least-squares Monte Carlo](../longstaff_schwartz/README.md).

## In this folder

- [cashflows.cuh](cashflows.cuh) · [quote_resolution.cuh](quote_resolution.cuh) — Value scheduled payments and resolve relative contract quotes.
- [one_factor_affine.cuh](one_factor_affine.cuh) · [gaussian_bond_option.cuh](gaussian_bond_option.cuh) — Conditional bond prices and Gaussian bond-option formulas.
- [jamshidian.cuh](jamshidian.cuh) · [jamshidian_cooperative.cuh](jamshidian_cooperative.cuh) — Decompose one-factor European swaptions into bond options.
- [correlated_gaussian_rate.cuh](correlated_gaussian_rate.cuh) · [correlated_two_factor_gaussian_rate.cuh](correlated_two_factor_gaussian_rate.cuh) — Advance Gaussian rates alongside other assets.
- [price_gradients/](price_gradients/) — Prepare and evaluate rate and contract sensitivities.
- [analytics_concepts.cuh](analytics_concepts.cuh) — Interfaces for shared bond, rate and swaption analytics.
- [bermudan_swaption_continuation_state.cuh](bermudan_swaption_continuation_state.cuh) — Generic structure-of-arrays projections of joint short-rate states for early exercise.
- [fitted_correlated_rate.cuh](fitted_correlated_rate.cuh) — Curve fitting shared by correlated short-rate factors.
- [fixed-income-rate-identities-reference.md](fixed-income-rate-identities-reference.md) — Bond and rate identities used by the pricing routines.
- [mean-reverting-gaussian-transition-reference.md](mean-reverting-gaussian-transition-reference.md) — Derive the joint Gaussian transition for factors and their integrals.
- [mean_reverting_gaussian.cuh](mean_reverting_gaussian.cuh) — Stable reusable moments for one Gaussian mean-reverting factor.
- [no_curve.hpp](no_curve.hpp) — Placeholder for short-rate models without a fitted initial curve.
- [resolved_strike_filter.hpp](resolved_strike_filter.hpp) — Stable selection of fixed-income contracts with positive resolved rate strikes.
- [scalar_rate_continuation_state.cuh](scalar_rate_continuation_state.cuh) — Minimal structure-of-arrays scalar-rate projection for pricing without a pathwise integral.
- [swaption_side.cuh](swaption_side.cuh) — Compile-time orientation of an option on a payer or receiver swap.
