# Pricing · Longstaff–Schwartz · Equity · American option price gradients templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [product.cuh.tpl](product.cuh.tpl) · [product.cu.tpl](product.cu.tpl) — Expose contract pricing and dispatch it to the shared early-exercise engine.
