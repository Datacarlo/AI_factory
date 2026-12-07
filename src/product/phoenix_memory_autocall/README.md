# Phoenix memory autocall

An eligible coupon pays all $m_j$ missed periods plus the current one. Before maturity, spot at or above $A$ also returns principal and ends the note. At maturity, add $R_T$ to the last coupon.

```math
C_j=(1+m_j)c\,\mathbf1_{\{S_{t_j}\ge B\}},\qquad R_T=\begin{cases}1&S_T\ge H,\\ S_T/S_{\mathrm{ref}}& S_T \lt H.\end{cases}
```

Fixings are at Δ, 2Δ, …, T. The period coupon is c = annual coupon rate × Δ in years. Principal is one. A, B and H are the autocall, coupon and protection levels. Each cash flow is discounted to its own date.

On each live fixing pay Cⱼ. Before maturity a spot at or above A also returns principal and ends the note. At maturity add R_T to the final coupon. The reference spot is fixed at issue.

The counter mⱼ is the number of consecutive missed coupons before fixing j. It starts at zero and resets after payment. Unpaid memory expires at maturity.

Multiply each quoted spot ratio by the central S₀ to obtain its absolute contract level. Hold that level fixed for model sensitivities.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $T$ | `maturity` | Maturity in business days (`maturity_years` in years). |
| $\Delta$ | `observation_interval` | Fixing interval in business days (`observation_interval_years` in years). |
| $A/S_{\mathrm{ref}}$ | `autocall_barrier` | Early redemption level relative to the issue spot. |
| $B/S_{\mathrm{ref}}$ | `coupon_barrier` | Coupon level relative to the issue spot. |
| $H/S_{\mathrm{ref}}$ | `protection_barrier` | Capital protection level relative to the issue spot. |
| $c/\Delta$ | `annual_coupon_rate` | Annual coupon rate; $c$ is the coupon per fixing. |

### Fast-pricer inputs

`maturity_years` and `observation_interval_years` are expressed in years (business days divided by 252). When spot is a network input, pass `autocall_barrier`, `coupon_barrier`, `protection_barrier` in absolute spot units (dataset quote times issue spot). Otherwise use the quoted ratios at unit issue spot. For networks with a spot input, `reference_spot` is the spot fixed at issue.

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
