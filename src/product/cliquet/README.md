# Cliquet

Accumulate capped and floored period returns. Apply the global limits once, at maturity.

```math
r_j=p(S_{t_j}/S_{t_{j-1}}-1),\qquad 1+\mathrm{clip}_{[G_f,G_c]}\!\left(\sum_{j=1}^n\mathrm{clip}_{[L_f,L_c]}(r_j)\right).
```

The first period starts at issue. Apply participation p before the local floor and cap. Both local and global limits are dimensionless returns. After absorption, a zero-to-zero interval has raw return zero. The previous interval into zero retains its loss. Payment is at maturity.

## Dataset parameters

| Field | Meaning |
|---|---|
| `maturity` | Time from issue to maturity, in business days (252 per year). |
| `observation_interval` | Business days between consecutive return observations. |
| `participation_rate` | Multiplier applied to every periodic spot return. |
| `local_floor` | Lower bound applied to each periodic return. |
| `local_cap` | Upper bound applied to each periodic return. |
| `global_floor` | Lower bound applied to the accumulated return. |
| `global_cap` | Upper bound applied to the accumulated return. |

### Fast-pricer inputs

`maturity_years` and `observation_interval_years` are expressed in years (business days divided by 252).

## In this folder

- [parameters.hpp](parameters.hpp) — Contract inputs passed to the pricing engine.
- [pricing_policy.cuh](pricing_policy.cuh) — Observe the contract and compute its payoff.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
