# Contracts and payoffs

A product specifies what to observe, when to observe it and what to pay. Amounts below are undiscounted. The pricing engine discounts each payment at its payment date. Each contract page gives its payoff and the fields used in the product dataset. Dates use 252 business days per year.

A quote of 0.95 has different meanings across contracts. An equity vanilla fixes its strike at 95% of the issue spot. A forward start fixes it at 95% of the reset spot. A bond option uses 95% of the initial forward bond price. Caplets and swaptions quote a spread in annual rate units instead.

## In this folder

- [european_option/](european_option/) — Terminal call and put.
- [straddle/](straddle/) — Combined call and put at one strike.
- [digital_option/](digital_option/) · [asset_or_nothing_option/](asset_or_nothing_option/) — Binary payoffs settled in cash or in the asset.
- [gap_option/](gap_option/) — Separate trigger and payoff strikes.
- [forward_start_option/](forward_start_option/) — Strike fixed at a future reset.
- [american_option/](american_option/) — Early exercise of a call or put.
- [asian_option/](asian_option/) · [geometric_asian_option/](geometric_asian_option/) — Arithmetic and geometric averages of observed spots.
- [lookback_option/](lookback_option/) — Payoff on the running maximum.
- [up_and_in_option/](up_and_in_option/) · [up_and_out_option/](up_and_out_option/) — Upper knock-in and knock-out barriers.
- [down_and_in_option/](down_and_in_option/) · [down_and_out_option/](down_and_out_option/) — Lower knock-in and knock-out barriers.
- [double_knock_out_option/](double_knock_out_option/) — Upper and lower knock-out barriers.
- [up_one_touch/](up_one_touch/) · [up_no_touch/](up_no_touch/) — Cash payments conditional on hitting or avoiding an upper barrier.
- [range_accrual/](range_accrual/) — Coupons accrued inside a performance range.
- [cliquet/](cliquet/) — Locally capped and floored returns.
- [athena_autocall/](athena_autocall/) — Autocall with accumulated redemption gains.
- [phoenix_autocall/](phoenix_autocall/) · [phoenix_memory_autocall/](phoenix_memory_autocall/) — Coupon-bearing autocalls with and without coupon memory.
- [phoenix_coupon_memory_path_policy.cuh](phoenix_coupon_memory_path_policy.cuh) — Shared Phoenix coupon and redemption logic.
- [basket_call/](basket_call/) · [best_of_call/](best_of_call/) · [worst_of_call/](worst_of_call/) — Vanilla options on mean, best or worst performance.
- [terminal_basket_option_path_policy.cuh](terminal_basket_option_path_policy.cuh) · [terminal_basket_call_path_policy.cuh](terminal_basket_call_path_policy.cuh) — Shared terminal basket payoff and its original call interface.
- [basket_down_and_out_call/](basket_down_and_out_call/) — Call on the mean performance with a lower barrier.
- [multi_asset_autocall/](multi_asset_autocall/) — Autocalls with separate performance indicators for each condition.
- [rate_option/](rate_option/) — Caplets and floorlets.
- [zero_coupon_bond_option/](zero_coupon_bond_option/) · [zero_coupon_bond_up_and_out/](zero_coupon_bond_up_and_out/) — Bond options and the monitored upper-barrier call.
- [european_swaption/](european_swaption/) · [bermudan_swaption/](bermudan_swaption/) — Swap entry at one date or a choice of dates.

### Terminal equity options

- [European call or put](european_option/). A call pays max(S − K, 0) at maturity. A put pays max(K − S, 0).
- [Straddle](straddle/). A call and put with the same strike pay |S − K|.
- [Digital](digital_option/) and [asset or nothing](asset_or_nothing_option/). Crossing the terminal strike pays a fixed cash amount or one unit of the asset, respectively.
- [Gap option](gap_option/). One strike determines whether the option pays. A separate strike determines the amount. A triggered call pays S minus the payoff strike, which can be negative.
- [Forward start](forward_start_option/). The absolute strike is a multiplier times the spot observed at the reset date. The call or put settles at maturity.

### Path-dependent equity options

- [Arithmetic Asian](asian_option/) and [geometric Asian](geometric_asian_option/). Apply a call or put payoff to the arithmetic or geometric average of the observed spots.
- [Fixed-strike lookback call](lookback_option/). Pay the positive part of the observed maximum spot minus the strike.
- [Up and in](up_and_in_option/), [up and out](up_and_out_option/), [down and in](down_and_in_option/) and [down and out](down_and_out_option/). A monitored crossing activates or extinguishes the vanilla payoff. A [double knock-out](double_knock_out_option/) expires worthless if either barrier is breached.
- [Up one-touch](up_one_touch/) and [up no-touch](up_no_touch/). Pay cash at maturity if the upper level was reached, or if it was never reached, respectively. The recipe gives the monitoring grid.
- [Range accrual](range_accrual/). At each fixing, compare spot divided by initial spot with the two inclusive bounds. At maturity pay principal plus the coupons accrued on qualifying fixings.
- [Cliquet](cliquet/). Multiply each period’s return by its participation rate and clip it to the local bounds. Sum the clipped returns and apply the global bounds. Pay one plus this return at maturity.
- [American call or put](american_option/). The holder can exercise before or at maturity. The numerical price compares immediate exercise with estimated continuation on an exercise grid.

### Autocalls

[Athena](athena_autocall/) accumulates gain until a qualifying redemption. [Phoenix](phoenix_autocall/) tests a coupon at each fixing. [Phoenix with memory](phoenix_memory_autocall/) also pays missed coupons when the coupon condition next holds. A surviving note tests capital protection at maturity.

### Multi-asset products

[Basket](basket_call/), [best-of](best_of_call/) and [worst-of](worst_of_call/) options use the average, highest or lowest terminal performance. Each asset is divided by its own initial spot. The [basket down-and-out call](basket_down_and_out_call/) monitors the average performance. [Multi-asset autocalls](multi_asset_autocall/README.md) specify which performance drives each condition.

### Interest rate products

- [Caplet or floorlet](rate_option/). On the payment date, pay notional times the accrual fraction times the positive difference between the reset rate and strike (reversed for a floorlet).
- [Bond call or put](zero_coupon_bond_option/). At option expiry T, compare the price of a bond maturing at U > T with the strike. The [up-and-out bond call](zero_coupon_bond_up_and_out/README.md) also monitors an upper bond-price barrier.
- [European swaption](european_swaption/). At exercise the holder may enter a fixed-for-floating swap. A payer pays the fixed rate. A receiver receives it.
- [Bermudan swaption](bermudan_swaption/). At each allowed exercise date, value the remaining payments of a swap with a common final maturity. Exercise ends the option.

See [quote resolution](../fixed_income/README.md) and [observation dates](../schedule/README.md) for the units and reference levels.
