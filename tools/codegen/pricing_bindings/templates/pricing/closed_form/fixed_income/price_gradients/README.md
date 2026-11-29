# Pricing · Closed form · Fixed income · price sensitivities templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [european_swaption.cuh.tpl](european_swaption.cuh.tpl) · [european_swaption.cu.tpl](european_swaption.cu.tpl) — Generate the European swaption sensitivity binding.
- [scalar_product.cuh.tpl](scalar_product.cuh.tpl) · [scalar_product.cu.tpl](scalar_product.cu.tpl) — Generate the scalar product sensitivity binding.
- [shared_scalar_evaluation_policy.cu.tpl](shared_scalar_evaluation_policy.cu.tpl) — Reuse scalar analytical valuations across bumped parameters.
