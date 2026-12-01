# Up-and-out call on a zero-coupon bond

The underlying bond pays one at U. The option expires at T < U. Let qK be the quoted strike and qB the quoted upper barrier. Resolve their absolute levels at issue.

- **Strike** K = qK × P(0,U)/P(0,T).
- **Barrier** B = qB × P(0,U).

For example, if P(0,U) = 0.90 and P(0,T) = 0.96, quotes qK = 1 and qB = 1.05 give K = 0.9375 and B = 0.945.

## Monitoring

If P(t,U) < B at every monitored date, the payment at T is N × max(P(T,U) − K, 0). Equality knocks out the call. Monitoring includes inception and expiry. Each path discounts its payment using the accumulated short rate.

The recipe gives the monitoring grid. A path can cross and return between two observations. For a knock-out, discrete monitoring therefore allows some payoffs that continuous monitoring would extinguish. The reported sampling error covers Monte Carlo variability on the chosen grid.

See the [pricing policy](pricing_policy.cuh) and [rate models](../../model/fixed_income/README.md).

## Dataset parameters

| Field | Meaning |
|---|---|
| `notional` | Units of a zero-coupon bond paying 1 currency unit at U. |
| `strike` | Dimensionless ratio to P(0,U)/P(0,T). |
| `barrier` | Dimensionless ratio qB to P(0,U). |
| `option_expiry` | Payoff date T in business days. |
| `bond_maturity` | Bond face-value date U > T in business days. |

## In this folder

- [quote_convention.json](quote_convention.json) — Reference bond prices for the strike and barrier.
- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
- [prepared_bond_policy.cuh](prepared_bond_policy.cuh) — Reuse affine coefficients across all paths of a grid-monitored bond barrier.
