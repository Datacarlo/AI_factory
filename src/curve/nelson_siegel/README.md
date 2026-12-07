# Nelson–Siegel curve

This directory implements the analytical continuously compounded
Nelson–Siegel zero curve. See
[Nelson and Siegel (1987)](https://doi.org/10.1086/296409).

## Parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $\beta_0$ | `beta0` | Long-run zero-rate level |
| $\beta_1$ | `beta1` | Short-end slope coefficient |
| $\beta_2$ | `beta2` | First curvature coefficient |
| $\tau$ | `tau` | Decay time in years |

## Parameterization

For a maturity $T$ in years, define the loading and discount factor by

```math
B(x)=\frac{1-e^{-x}}{x},\qquad B(0)=1,\qquad P(0,T)=e^{-Tz(0,T)}.
```

The continuously compounded zero rate is

```math
x=T/\tau,\quad z(0,T)=\beta_0+\beta_1 B(x)+\beta_2\big(B(x)-e^{-x}\big).
```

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
