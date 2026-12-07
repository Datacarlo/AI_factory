# Svensson curve

This directory implements the analytical continuously compounded Svensson
extension of Nelson–Siegel. See
[Svensson (1994)](https://doi.org/10.5089/9781451853759.001).

## Parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $\beta_0$ | `beta0` | Long-run zero-rate level |
| $\beta_1$ | `beta1` | Short-end slope coefficient |
| $\beta_2$ | `beta2` | First curvature coefficient |
| $\beta_3$ | `beta3` | Second curvature coefficient |
| $\tau_1$ | `tau1` | First decay time in years |
| $\tau_2$ | `tau2` | Second decay time in years |

## Parameterization

For a maturity $T$ in years, define the loading and discount factor by

```math
B(x)=\frac{1-e^{-x}}{x},\qquad B(0)=1,\qquad P(0,T)=e^{-Tz(0,T)}.
```

The continuously compounded zero rate is

```math
x_i=T/\tau_i,\quad z(0,T)=\beta_0+\beta_1 B(x_1)+\beta_2\big(B(x_1)-e^{-x_1}\big)+\beta_3\big(B(x_2)-e^{-x_2}\big).
```

## Implementation

Implementation: [`term_structure.cuh`](term_structure.cuh) · [`term_structure_impl.cuh`](term_structure_impl.cuh) · [family contract](../README.md).

## Evaluation near zero

No term-structure grid is stored. Both `(1-exp(-x))/x` loadings use a short
series near zero and `expm1f` elsewhere. Log discounts are evaluated before
exponentiation for stable ratios. All curve values are FP32 and fast-math is
forbidden.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [term_structure.cuh](term_structure.cuh) · [term_structure_impl.cuh](term_structure_impl.cuh) — Evaluate the curve at a requested maturity.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [instantaneous_forward.cuh](instantaneous_forward.cuh) — Host FP64 and host/device FP32 Svensson instantaneous-forward formula.
