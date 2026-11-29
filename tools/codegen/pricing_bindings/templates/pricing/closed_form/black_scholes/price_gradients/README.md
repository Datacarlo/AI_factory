# Pricing · Closed form · Black–Scholes · price sensitivities templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [device_prepared_european_option.cu.tpl](device_prepared_european_option.cu.tpl) — Evaluate European option sensitivities with GPU-prepared inputs.
- [device_prepared_product.cu.tpl](device_prepared_product.cu.tpl) — Evaluate contract sensitivities with GPU-prepared inputs.
