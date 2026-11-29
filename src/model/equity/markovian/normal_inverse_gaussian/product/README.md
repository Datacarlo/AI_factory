# Normal inverse gaussian pricing functions

Start with the contract name. The base filename gives the price, `_price_delta` adds the spot delta, and `_price_gradients` adds selected model and product sensitivities. Open the `.cuh` header for the callable interface. A matching `.cu` file connects it to the pricing engine.

## In this folder

- [european_option.cuh](european_option.cuh) · [european_option.cu](european_option.cu) — Price a call or put from the terminal spot.
- [athena_autocall_price_delta.cuh](athena_autocall_price_delta.cuh) · [athena_autocall_price_delta.cu](athena_autocall_price_delta.cu) — Compute the Athena note’s price and spot delta with its scheduled coupon and redemption decisions.
- [american_option_price_gradients.cuh](american_option_price_gradients.cuh) · [american_option_price_gradients.cu](american_option_price_gradients.cu) — Replay exercise decisions to estimate American option sensitivities.
