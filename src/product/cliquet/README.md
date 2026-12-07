# Cliquet

At maturity, repay principal plus the capped and floored sum of locally clipped returns. A zero-to-zero period contributes zero.

```math
r_j=p(S_{t_j}/S_{t_{j-1}}-1),\qquad 1+\mathrm{clip}_{[G_f,G_c]}\!\left(\sum_{j=1}^n\mathrm{clip}_{[L_f,L_c]}(r_j)\right).
```

The first period starts at issue. Apply participation p before the local floor and cap. Both local and global limits are dimensionless returns. After absorption, a zero-to-zero interval has raw return zero. The previous interval into zero retains its loss. Payment is at maturity.

## Dataset parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $T$ | `maturity` | Maturity in business days (`maturity_years` in years). |
| $\Delta$ | `observation_interval` | Fixing interval in business days (`observation_interval_years` in years). |
| $p$ | `participation_rate` | Participation in each period return. |
| $L_f$ | `local_floor` | Floor on each period return. |
| $L_c$ | `local_cap` | Cap on each period return. |
| $G_f$ | `global_floor` | Floor on the cumulative return. |
| $G_c$ | `global_cap` | Cap on the cumulative return. |

### Fast-pricer inputs

`maturity_years` and `observation_interval_years` are expressed in years (business days divided by 252).

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
