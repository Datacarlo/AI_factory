# Price dataset generation

These routines assemble the model and contract rows, select a pricing engine and write the results. The catalogue generator supplies the input files and settings. Use the [catalogue](../../catalog/README.md) to reproduce a dataset and the [library](../../src/README.md) to inspect its pricing method.

## In this folder

- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [american_option_price_generation.cuh](american_option_price_generation.cuh) — Shared host pipeline for American-option price datasets.
- [bermudan_swaption_price_generation.cuh](bermudan_swaption_price_generation.cuh) — Shared host pipeline for co-terminal Bermudan-swaption price datasets.
- [cross_asset_price_generation.cuh](cross_asset_price_generation.cuh) — Offline runner for correlated equity baskets under one short-rate policy.
- [equity_price_delta_generation.cuh](equity_price_delta_generation.cuh) — Generate a price and its spot delta together.
- [equity_price_generation.cuh](equity_price_generation.cuh) — Generic offline assembly for generated equity price recipes.
- [european_swaption_monte_carlo_generation.cuh](european_swaption_monte_carlo_generation.cuh) — Aligned European-swaption MC generation: bounded launches, warmup and publication.
