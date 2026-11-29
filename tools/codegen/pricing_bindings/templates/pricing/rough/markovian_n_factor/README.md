# Pricing · Rough · finite-factor lift templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [product_binding.cuh.tpl](product_binding.cuh.tpl) · [product_binding.cu.tpl](product_binding.cu.tpl) — Expose contract pricing and dispatch it to the shared pricing engine.
- [product_price_delta.cuh.tpl](product_price_delta.cuh.tpl) · [product_price_delta.cu.tpl](product_price_delta.cu.tpl) — Instantiate the paired price and spot-delta calculation.
