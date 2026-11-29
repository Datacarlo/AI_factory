# Equity pricing conventions

A product can quote a strike or barrier relative to the initial spot. The [quote resolver](spot_relative_product.hpp) converts it to the absolute contract level used by the pricing engine. A model bump keeps that contractual level fixed. An intrinsically normalized observation, such as a range-accrual performance or cliquet return, keeps its own definition.

[Equity contracts](../product/README.md) · [Sensitivities](../price_gradients/README.md)

## In this folder

- [spot_relative_product.hpp](spot_relative_product.hpp) — Resolve quoted strikes and barriers at the central spot.
- [path_product_policy.cuh](path_product_policy.cuh) · [path_product_monte_carlo_policy.cuh](path_product_monte_carlo_policy.cuh) — Connect a contract’s observation rules to Monte Carlo pricing.
- [barrier_pricing_policy.cuh](barrier_pricing_policy.cuh) — Shared monitoring rules for knock-in, knock-out and touch contracts.
- [price_delta/](price_delta/) · [price_gradients/](price_gradients/) — Spot delta and sensitivities to model or contract parameters.
