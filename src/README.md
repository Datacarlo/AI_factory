# Pricing library

A price combines a model, a contract and a numerical method. For example, a Heston call uses the [Heston dynamics](model/equity/markovian/heston/README.md) and a [European payoff](product/european_option/). Its dataset recipe selects the pricing engine.

## In this folder

### Models and contracts

- [model/](model/) — Equity and short-rate models, their parameters and their simulation rules.
- [product/](product/) — Contract terms, observation rules and payoffs for each product.
- [curve/](curve/) — Flat, Nelson–Siegel and Svensson yield curves.
- [correlation/](correlation/) — Load correlation matrices and prepare the factors used to correlate Brownian draws.
- [dynamics/](dynamics/) — Advance a model state and notify the contract at observation times.
- [equity/](equity/) — Resolve spot-relative terms and connect equity dynamics to payoff evaluation.
- [fixed_income/](fixed_income/) — Bond and swap valuation, rate conventions and shared short-rate calculations.
- [payoff/](payoff/) — Call, put and barrier primitives shared across contracts.
- [schedule/](schedule/) — Map contractual dates to simulation steps.

### Pricing and simulation

- [closed_form/](closed_form/) — Evaluate analytical prices and sensitivities on the GPU.
- [monte_carlo/](monte_carlo/) — Simulate paths and reduce discounted payoffs into prices and standard errors.
- [longstaff_schwartz/](longstaff_schwartz/) — Estimate continuation values and replay exercise decisions for sensitivities.
- [multi_asset/](multi_asset/) — Simulate correlated assets and a discount rate for a joint payoff.
- [volterra/](volterra/) — Simulate rough volatility by FFT convolution or a finite-factor lift.
- [price_gradients/](price_gradients/) — Choose parameters to bump and combine scenario values into derivatives.
- [implied_volatility/](implied_volatility/) — Invert a European option price to obtain its Black–Scholes implied volatility.
- [sample.cuh](sample.cuh) · [sample/](sample/) — Public sampling interface and the routines that draw model parameters, schedules and paths.

### Data and numerical utilities

- [datasets/](datasets/) — Validate inputs shared by the numerical routines.
- [pricing_rows/](pricing_rows/) — Map each output row to its model, product and other source rows.
- [philox/](philox/) — Generate reproducible random draws for paths and bumped scenarios.
- [probability/](probability/) — Evaluate distribution functions used by pricing formulas.
- [cuda/](cuda/) — Check GPU calls and report launch errors.
- [compensated_sum.cuh](compensated_sum.cuh) — Accumulate path values in single precision with a rounding-error correction.
- [workspace_layout.hpp](workspace_layout.hpp) — Calculate aligned offsets and sizes for temporary memory.
