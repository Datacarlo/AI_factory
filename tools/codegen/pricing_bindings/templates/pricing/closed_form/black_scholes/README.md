# Pricing · Closed form · Black–Scholes templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [asset_or_nothing_option.cuh.tpl](asset_or_nothing_option.cuh.tpl) · [asset_or_nothing_option.cu.tpl](asset_or_nothing_option.cu.tpl) — Generate the asset or nothing option pricing binding.
- [asset_or_nothing_option_impl.cuh.tpl](asset_or_nothing_option_impl.cuh.tpl) — Implement the asset or nothing option pricing binding.
- [digital_option.cuh.tpl](digital_option.cuh.tpl) · [digital_option.cu.tpl](digital_option.cu.tpl) — Generate the digital option pricing binding.
- [digital_option_impl.cuh.tpl](digital_option_impl.cuh.tpl) — Implement the digital option pricing binding.
- [european_option.cuh.tpl](european_option.cuh.tpl) · [european_option.cu.tpl](european_option.cu.tpl) — Generate the European option pricing binding.
- [forward_start_option.cuh.tpl](forward_start_option.cuh.tpl) · [forward_start_option.cu.tpl](forward_start_option.cu.tpl) — Generate the forward start option pricing binding.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
