# Nelson–Siegel curve

This directory implements the analytical continuously compounded
Nelson–Siegel zero curve. See
[Nelson and Siegel (1987)](https://doi.org/10.1086/296409).

## Parameters

| Symbol | Dataset field |
|---|---|
| $\beta_0$ | `beta0` |
| $\beta_1$ | `beta1` |
| $\beta_2$ | `beta2` |
| $\tau$ | `tau` |

## Parameterization

For `x = T/tau`, the continuously compounded zero rate is

```text
z(0,T) = beta0
       + beta1 (1-exp(-x))/x
       + beta2 ((1-exp(-x))/x - exp(-x)).
```

The discount factor is `P(0,T) = exp(-T z(0,T))`. The instantaneous forward is
derived analytically rather than numerically differentiated.

## Implementation

Implementation: [`term_structure.cuh`](term_structure.cuh) · [`term_structure_impl.cuh`](term_structure_impl.cuh) · [family contract](../README.md).

## Evaluation near zero

No term-structure grid is stored. Near `T=0`, `(1-exp(-x))/x` uses a short
series; elsewhere it uses `expm1f` to avoid cancellation. Log discounts are
computed before exponentiation so ratios remain stable. All curve values are
FP32 and fast-math is forbidden.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [term_structure.cuh](term_structure.cuh) · [term_structure_impl.cuh](term_structure_impl.cuh) — Evaluate the curve at a requested maturity.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [instantaneous_forward.cuh](instantaneous_forward.cuh) — Host FP64 and host/device FP32 Nelson-Siegel instantaneous-forward formula.
