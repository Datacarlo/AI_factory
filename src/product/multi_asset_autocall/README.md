# Multi-asset autocalls

Divide each spot by its own initial price. A contract can observe the minimum (worst-of), maximum (best-of) or equal-weight mean (basket). The product row specifies the indicator for redemption, coupon, protection and terminal loss wherever applicable. The catalogue’s all-worst-of notes use the weakest performance for every condition, minᵢ Sᵢ(t)/Sᵢ(0).

## On a fixing date

There is no fixing at inception. The first is one observation interval after issue. Compare the selected performance with the barrier at each contractual date. Equality satisfies the condition. The coupon per period is the annual coupon rate times the interval in years.

- **Athena** pays 1 + jc on a successful call at fixing j, where c is the coupon per period. It pays no separate intermediate coupon.
- **Phoenix** pays c on each eligible fixing. A successful early call also returns principal.
- **Phoenix with memory** accumulates missed coupons. After m missed coupons, the next eligible fixing pays (m + 1)c and clears the balance.

## At maturity

If still alive, test capital protection at the final fixing. Protected capital pays one. If protection fails, pay the loss indicator. Athena applies its final call condition first. Phoenix also evaluates the final coupon condition, including any eligible memory.

Each payment uses the discount factor to its own date. The [payoff policies](pricing_policy.cuh) share the [correlated simulation engine](../../multi_asset/README.md).

## Dataset parameters

| Field | Meaning |
|---|---|
| `maturity` | Time from issue to maturity, in business days (252 per year). |
| `observation_interval` | Business days between fixings (252 per year). |
| `annual_coupon_rate` | Annual coupon rate on unit principal. |
| `autocall_barrier` | Threshold on the selected performance. |
| `protection_barrier` | Threshold on the selected performance. |
| `coupon_barrier` | Threshold on the selected performance. |
| `autocall_indicator` | Performance used for early redemption. |
| `protection_indicator` | Performance used for the final protection test. |
| `loss_indicator` | Performance repaid if protection fails. |
| `coupon_indicator` | Performance used for the coupon test (Phoenix only). |

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Contract inputs and their admissible values.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
