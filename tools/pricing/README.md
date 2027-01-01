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
- [european_swaption_price_generation.cuh](european_swaption_price_generation.cuh) — Host pipeline shared by regular-schedule European-swaption price generators.
- [five_equity_cir_generation.cuh](five_equity_cir_generation.cuh) — Connect the five equity models and the CIR rate to the joint simulation engine.
- [heterogeneous_rough_price_generation.cuh](heterogeneous_rough_price_generation.cuh) — Static rough-type composition for volatility-first multi-asset pricing.
- [homogeneous_equity_cir_generation.cuh](homogeneous_equity_cir_generation.cuh) — Five independent mother slots of one equity family, with a correlated CIR rate.
- [joint_hybrid_bridge.cuh](joint_hybrid_bridge.cuh) — Compute within-step correlations for rough Stein–Stein and log-modulated rough Bergomi before simulating paths.
- [multi_asset_price_generation.cuh](multi_asset_price_generation.cuh) — Offline execution for static multi-asset model compositions.
- [prepared_price_delta_generation.cuh](prepared_price_delta_generation.cuh) — Prepare one N-factor plan per model, then reuse the paired-output runner.
- [volterra_price_delta_generation.cuh](volterra_price_delta_generation.cuh) — Reuse one convolution workspace across constructed rough price-delta rows.
- [zero_coupon_bond_up_and_out_generation.cuh](zero_coupon_bond_up_and_out_generation.cuh) — Grid-monitored fixed-income bond barrier generation with explicit MC provenance.
