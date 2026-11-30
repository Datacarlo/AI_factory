# Pricing · Closed form · Black–Scholes templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [asset_or_nothing_option.cu.tpl](asset_or_nothing_option.cu.tpl) · [asset_or_nothing_option.cuh.tpl](asset_or_nothing_option.cuh.tpl) · [asset_or_nothing_option_impl.cuh.tpl](asset_or_nothing_option_impl.cuh.tpl) — Generate the asset-or-nothing option closed-form binding.
- [digital_option.cu.tpl](digital_option.cu.tpl) · [digital_option.cuh.tpl](digital_option.cuh.tpl) · [digital_option_impl.cuh.tpl](digital_option_impl.cuh.tpl) — Generate the digital option closed-form binding.
- [european_option.cu.tpl](european_option.cu.tpl) · [european_option.cuh.tpl](european_option.cuh.tpl) — Generate the European option closed-form binding.
- [forward_start_option.cu.tpl](forward_start_option.cu.tpl) · [forward_start_option.cuh.tpl](forward_start_option.cuh.tpl) · [forward_start_option_impl.cuh.tpl](forward_start_option_impl.cuh.tpl) — Generate the forward-start option closed-form binding.
- [gap_option.cu.tpl](gap_option.cu.tpl) · [gap_option.cuh.tpl](gap_option.cuh.tpl) · [gap_option_impl.cuh.tpl](gap_option_impl.cuh.tpl) — Generate the gap option closed-form binding.
- [geometric_asian_option.cu.tpl](geometric_asian_option.cu.tpl) · [geometric_asian_option.cuh.tpl](geometric_asian_option.cuh.tpl) · [geometric_asian_option_impl.cuh.tpl](geometric_asian_option_impl.cuh.tpl) — Generate the geometric Asian option closed-form binding.
- [price_gradients/](price_gradients/) — Templates for price sensitivities.
- [product_price_delta.cu.tpl](product_price_delta.cu.tpl) · [product_price_delta.cuh.tpl](product_price_delta.cuh.tpl) — Generate the shared price and spot-delta binding.
- [range_accrual.cu.tpl](range_accrual.cu.tpl) · [range_accrual.cuh.tpl](range_accrual.cuh.tpl) · [range_accrual_impl.cuh.tpl](range_accrual_impl.cuh.tpl) — Generate the range accrual closed-form binding.
- [straddle.cu.tpl](straddle.cu.tpl) · [straddle.cuh.tpl](straddle.cuh.tpl) · [straddle_impl.cuh.tpl](straddle_impl.cuh.tpl) — Generate the straddle closed-form binding.
