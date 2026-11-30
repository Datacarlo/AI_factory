# Equity pricing conventions

A product can quote a strike or barrier relative to the initial spot. The [quote resolver](spot_relative_product.hpp) converts it to the absolute contract level used by the pricing engine. A model bump keeps that contractual level fixed. An intrinsically normalized observation, such as a range-accrual performance or cliquet return, keeps its own definition.

[Equity contracts](../product/README.md) · [Sensitivities](../price_gradients/README.md)

## In this folder

- [spot_relative_product.hpp](spot_relative_product.hpp) — Resolve quoted strikes and barriers at the central spot.
- [concepts.cuh](concepts.cuh) — Check which observations an equity model exposes.
- [absorbing_lamperti.cuh](absorbing_lamperti.cuh) — Advance a CEV spot in Lamperti coordinates with absorption at zero.
- [discount.cuh](discount.cuh) — Discount cash flows at a constant rate.
- [handlers.cuh](handlers.cuh) — Accumulate observations along a path.
- [path_product_policy.cuh](path_product_policy.cuh) · [path_product_monte_carlo_policy.cuh](path_product_monte_carlo_policy.cuh) — Connect contract observations and payoffs to the Monte Carlo engine.
- [prepared_path_product_pricing.cuh](prepared_path_product_pricing.cuh) — Launch path-dependent pricing with precomputed model inputs.
- [barrier_pricing_policy.cuh](barrier_pricing_policy.cuh) — Monitor crossings for barrier and touch payoffs.
- [price_delta/](price_delta/) — Calculate the price and its spot delta together.
- [price_gradients/](price_gradients/) — Differentiate prices with respect to selected contract and model parameters.
