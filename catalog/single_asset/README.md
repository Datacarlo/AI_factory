# Single-asset pricing

Choose [equity](equity/) or [fixed income](fixed_income/), then a model and a product. Products appear directly under models with a price-gradient campaign. Other models keep their price datasets under `prices/`. Each pricing row contains the contract, its model parameters and any curve parameters.

For prices and gradients, the recipe gives the sensitivity coordinates and bump rules. For Bermudan swaptions, it also identifies the [exercise replay](../../src/longstaff_schwartz/price_gradients/README.md).

## In this folder

- [equity/](equity/) — Single-underlying equity contracts, grouped by model.
- [fixed_income/](fixed_income/) — Interest rate contracts, including curve-fitted models.
