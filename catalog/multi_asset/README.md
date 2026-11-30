# Multi-asset pricing

Choose a contract, then a combination of assets and discount rate. Each recipe names the underlying models, the correlation matrices and the product terms. Its row mapping specifies which inputs form each pricing example.

For autocalls, the [contract guide](../../src/product/multi_asset_autocall/README.md) explains the coupon, redemption and protection conditions.

## In this folder

- [basket_option/](basket_option/) · [best_of_option/](best_of_option/) · [worst_of_option/](worst_of_option/) — Vanilla options on the mean, highest or lowest asset performance.
- [basket_down_and_out_call/](basket_down_and_out_call/) — A call knocked out when the monitored mean reaches the lower barrier.
- [multi_asset_athena_autocall/](multi_asset_athena_autocall/) · [multi_asset_phoenix_autocall/](multi_asset_phoenix_autocall/) · [multi_asset_phoenix_memory_autocall/](multi_asset_phoenix_memory_autocall/) — Autocalls with distinct redemption and coupon rules.
- [.gitkeep](.gitkeep) — Git placeholder for this catalogue directory.
