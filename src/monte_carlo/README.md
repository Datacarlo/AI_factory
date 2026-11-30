# Monte Carlo pricing

Simulate a path, observe the contract on its scheduled dates and discount each cash flow to the valuation date. The average discounted payoff estimates the price. With a stochastic short rate, the path discount to time t is exp(−∫₀ᵗ r(s) ds).

The price standard error is the sample standard deviation of the discounted payoffs divided by the square root of the number of paths. Increasing the path count reduces sampling error. Finer time steps address a different error, the approximation of the dynamics or monitoring dates.

GPU blocks accumulate partial payoff moments. A reduction combines them for each price. The recipe records the path count and numerical method.

## In this folder

- [monte_carlo_kernel.cuh](monte_carlo_kernel.cuh) — Simulate paths for a price and accumulate discounted payoffs.
- [reductions.cuh](reductions.cuh) · [pricing_moments_kernel.cuh](pricing_moments_kernel.cuh) — Combine payoff moments and compute the price and its sampling error.
- [monte_carlo_price_delta_kernel.cuh](monte_carlo_price_delta_kernel.cuh) — Estimate spot delta with paired paths.
- [price_gradients/](price_gradients/) — Replay shared draws across sensitivity scenarios.
- [block_preparation_workspace.cuh](block_preparation_workspace.cuh) — Optional per-block storage for deterministic path preparation.
- [concepts.cuh](concepts.cuh) — Compile-time contract for scalar Monte Carlo pricing policies.
