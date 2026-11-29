# Hull–White pricing functions · Nelson–Siegel

Each contract has a price function and a `_price_gradients` function for selected sensitivities. These functions use the Nelson–Siegel initial curve. Open the `.cuh` header for the callable interface. A matching `.cu` file connects it to the pricing engine.

## In this folder

- [rate_option.cuh](rate_option.cuh) · [rate_option.cu](rate_option.cu) — Price a caplet or floorlet.
- [zero_coupon_bond_up_and_out.cuh](zero_coupon_bond_up_and_out.cuh) · [zero_coupon_bond_up_and_out.cu](zero_coupon_bond_up_and_out.cu) — Price a bond call with an upper knock-out barrier.
- [bermudan_swaption_price_gradients.cuh](bermudan_swaption_price_gradients.cuh) · [bermudan_swaption_price_gradients.cu](bermudan_swaption_price_gradients.cu) — Evaluate sensitivities of a swaption with several exercise dates.
