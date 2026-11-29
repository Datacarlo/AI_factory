# Pricing · Longstaff–Schwartz · Equity templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [american_option_price_delta.cuh.tpl](american_option_price_delta.cuh.tpl) · [american_option_price_delta.cu.tpl](american_option_price_delta.cu.tpl) — Evaluate American prices and spot deltas with exercise replay.
- [american_option_price_gradients/](american_option_price_gradients/) — American option sensitivities under frozen replay.
