# Correlated assets and interest rates

A path contains every equity asset and the discount rate. Factor parameters specify each asset’s dynamics. A separate correlation matrix describes the Brownian drivers, including spot–volatility and equity–rate correlations when those factors exist.

A triangular factor of the matrix transforms independent normals into correlated shocks. Auxiliary draws such as jump counts retain their own random sources. Rough models prepare the required volatility history before the assets and payoff are reconstructed.

For basket, best-of and worst-of products, each performance is the current spot divided by that asset’s initial spot. The payoff uses the average, maximum or minimum performance. Each autocall cash flow uses its own date’s path discount. See [autocall terms](../product/multi_asset_autocall/README.md) and the [Brownian transformation](../correlation/correlated_brownian.cuh).

## In this folder

- [markovian_pack.cuh](markovian_pack.cuh) · [rough_pack.cuh](rough_pack.cuh) — Combine asset models and keep each model’s state.
- [markovian_price_kernel.cuh](markovian_price_kernel.cuh) · [rough_price_kernel.cuh](rough_price_kernel.cuh) — Simulate the correlated assets and evaluate the contract.
- [fractional_hybrid_bridge.cuh](fractional_hybrid_bridge.cuh) — Correlate the within-step innovations of rough Gaussian factors.
- [rate_adjusted_model_group.cuh](rate_adjusted_model_group.cuh) · [equity_rate_price_kernel.cuh](equity_rate_price_kernel.cuh) — Include stochastic carry and discounting.
- [equity_basket_observation.cuh](equity_basket_observation.cuh) — Compute normalized basket, best-of and worst-of performances.
- [concepts.cuh](concepts.cuh) — Contracts for correlated multi-asset transitions.
- [limits.cuh](limits.cuh) — Limit the Brownian dimension so the packed Cholesky factor fits in shared memory.
