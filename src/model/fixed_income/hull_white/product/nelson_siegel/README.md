# Hull–White pricing functions · Nelson–Siegel

Each contract has a price function and a `_price_gradients` function for selected sensitivities. These functions use the Nelson–Siegel initial curve. Open the `.cuh` header for the callable interface. A matching `.cu` file connects it to the pricing engine.

## In this folder

| Contract | Price | Gradients |
| --- | --- | --- |
| Bermudan swaption | [Header](bermudan_swaption.cuh) · [CUDA](bermudan_swaption.cu) | [Header](bermudan_swaption_price_gradients.cuh) · [CUDA](bermudan_swaption_price_gradients.cu) |
| European swaption | [Header](european_swaption.cuh) · [CUDA](european_swaption.cu) | [Header](european_swaption_price_gradients.cuh) · [CUDA](european_swaption_price_gradients.cu) |
| Caplet or floorlet | [Header](rate_option.cuh) · [CUDA](rate_option.cu) | [Header](rate_option_price_gradients.cuh) · [CUDA](rate_option_price_gradients.cu) |
| Zero-coupon bond option | [Header](zero_coupon_bond_option.cuh) · [CUDA](zero_coupon_bond_option.cu) | [Header](zero_coupon_bond_option_price_gradients.cuh) · [CUDA](zero_coupon_bond_option_price_gradients.cu) |
| Up-and-out bond call | [Header](zero_coupon_bond_up_and_out.cuh) · [CUDA](zero_coupon_bond_up_and_out.cu) | [Header](zero_coupon_bond_up_and_out_price_gradients.cuh) · [CUDA](zero_coupon_bond_up_and_out_price_gradients.cu) |
