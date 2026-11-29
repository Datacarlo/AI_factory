# Pricing · Markovian templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [product_binding.cuh.tpl](product_binding.cuh.tpl) · [product_binding.cu.tpl](product_binding.cu.tpl) — Expose contract pricing and dispatch it to the shared pricing engine.
- [product_price_delta_binding.cuh.tpl](product_price_delta_binding.cuh.tpl) · [product_price_delta_binding.cu.tpl](product_price_delta_binding.cu.tpl) — Instantiate the paired price and spot-delta calculation.
- [product_price_delta_instantiation.cu.tpl](product_price_delta_instantiation.cu.tpl) — Instantiate the paired price and spot-delta calculation.
- [fixed_income/](fixed_income/) — Interest rate contracts and their pricing methods.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
