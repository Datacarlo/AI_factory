# Log modulated rough bergomi pricing functions

Start with the contract name. The base filename gives the price, `_price_delta` adds the spot delta, and `_price_gradients` adds selected model and product sensitivities. Open the `.cuh` header for the callable interface. A matching `.cu` file connects it to the pricing engine.

## In this folder

| Contract | Price | Spot delta | Gradients |
| --- | --- | --- | --- |
| Asian option | [Header](asian_option.cuh) · [CUDA](asian_option.cu) | [Header](asian_option_price_delta.cuh) · [CUDA](asian_option_price_delta.cu) | [Header](asian_option_price_gradients.cuh) |
| Asset-or-nothing option | [Header](asset_or_nothing_option.cuh) · [CUDA](asset_or_nothing_option.cu) | [Header](asset_or_nothing_option_price_delta.cuh) · [CUDA](asset_or_nothing_option_price_delta.cu) | [Header](asset_or_nothing_option_price_gradients.cuh) |
| Athena autocall | [Header](athena_autocall.cuh) · [CUDA](athena_autocall.cu) | [Header](athena_autocall_price_delta.cuh) · [CUDA](athena_autocall_price_delta.cu) | [Header](athena_autocall_price_gradients.cuh) |
| Cliquet | [Header](cliquet.cuh) · [CUDA](cliquet.cu) | [Header](cliquet_price_delta.cuh) · [CUDA](cliquet_price_delta.cu) | [Header](cliquet_price_gradients.cuh) |
| Digital option | [Header](digital_option.cuh) · [CUDA](digital_option.cu) | [Header](digital_option_price_delta.cuh) · [CUDA](digital_option_price_delta.cu) | [Header](digital_option_price_gradients.cuh) |
| Double knock-out option | [Header](double_knock_out_option.cuh) · [CUDA](double_knock_out_option.cu) | [Header](double_knock_out_option_price_delta.cuh) · [CUDA](double_knock_out_option_price_delta.cu) | [Header](double_knock_out_option_price_gradients.cuh) |
| Down and in option | [Header](down_and_in_option.cuh) · [CUDA](down_and_in_option.cu) | [Header](down_and_in_option_price_delta.cuh) · [CUDA](down_and_in_option_price_delta.cu) | [Header](down_and_in_option_price_gradients.cuh) |
| Down and out option | [Header](down_and_out_option.cuh) · [CUDA](down_and_out_option.cu) | [Header](down_and_out_option_price_delta.cuh) · [CUDA](down_and_out_option_price_delta.cu) | [Header](down_and_out_option_price_gradients.cuh) |
| European option | [Header](european_option.cuh) · [CUDA](european_option.cu) | [Header](european_option_price_delta.cuh) · [CUDA](european_option_price_delta.cu) | [Header](european_option_price_gradients.cuh) |
| Forward start option | [Header](forward_start_option.cuh) · [CUDA](forward_start_option.cu) | [Header](forward_start_option_price_delta.cuh) · [CUDA](forward_start_option_price_delta.cu) | [Header](forward_start_option_price_gradients.cuh) |
| Gap option | [Header](gap_option.cuh) · [CUDA](gap_option.cu) | [Header](gap_option_price_delta.cuh) · [CUDA](gap_option_price_delta.cu) | [Header](gap_option_price_gradients.cuh) |
| Geometric asian option | [Header](geometric_asian_option.cuh) · [CUDA](geometric_asian_option.cu) | [Header](geometric_asian_option_price_delta.cuh) · [CUDA](geometric_asian_option_price_delta.cu) | [Header](geometric_asian_option_price_gradients.cuh) |
| Lookback option | [Header](lookback_option.cuh) · [CUDA](lookback_option.cu) | [Header](lookback_option_price_delta.cuh) · [CUDA](lookback_option_price_delta.cu) | [Header](lookback_option_price_gradients.cuh) |
| Phoenix autocall | [Header](phoenix_autocall.cuh) · [CUDA](phoenix_autocall.cu) | [Header](phoenix_autocall_price_delta.cuh) · [CUDA](phoenix_autocall_price_delta.cu) | [Header](phoenix_autocall_price_gradients.cuh) |
| Phoenix autocall with memory | [Header](phoenix_memory_autocall.cuh) · [CUDA](phoenix_memory_autocall.cu) | [Header](phoenix_memory_autocall_price_delta.cuh) · [CUDA](phoenix_memory_autocall_price_delta.cu) | [Header](phoenix_memory_autocall_price_gradients.cuh) |
| Range accrual | [Header](range_accrual.cuh) · [CUDA](range_accrual.cu) | [Header](range_accrual_price_delta.cuh) · [CUDA](range_accrual_price_delta.cu) | [Header](range_accrual_price_gradients.cuh) |
| Straddle | [Header](straddle.cuh) · [CUDA](straddle.cu) | [Header](straddle_price_delta.cuh) · [CUDA](straddle_price_delta.cu) | [Header](straddle_price_gradients.cuh) |
| Up and in option | [Header](up_and_in_option.cuh) · [CUDA](up_and_in_option.cu) | [Header](up_and_in_option_price_delta.cuh) · [CUDA](up_and_in_option_price_delta.cu) | [Header](up_and_in_option_price_gradients.cuh) |
| Up and out option | [Header](up_and_out_option.cuh) · [CUDA](up_and_out_option.cu) | [Header](up_and_out_option_price_delta.cuh) · [CUDA](up_and_out_option_price_delta.cu) | [Header](up_and_out_option_price_gradients.cuh) |
| Up no-touch | [Header](up_no_touch.cuh) · [CUDA](up_no_touch.cu) | [Header](up_no_touch_price_delta.cuh) · [CUDA](up_no_touch_price_delta.cu) | [Header](up_no_touch_price_gradients.cuh) |
| Up one-touch | [Header](up_one_touch.cuh) · [CUDA](up_one_touch.cu) | [Header](up_one_touch_price_delta.cuh) · [CUDA](up_one_touch_price_delta.cu) | [Header](up_one_touch_price_gradients.cuh) |
