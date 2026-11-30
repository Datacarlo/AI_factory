# Svensson curve

This directory implements the analytical continuously compounded Svensson
extension of Nelson–Siegel. See
[Svensson (1994)](https://doi.org/10.5089/9781451853759.001).

## Parameters

| Symbol | Dataset field |
|---|---|
| $\beta_0$ | `beta0` |
| $\beta_1$ | `beta1` |
| $\beta_2$ | `beta2` |
| $\beta_3$ | `beta3` |
| $\tau_1$ | `tau1` |
| $\tau_2$ | `tau2` |

## Parameterization

For `x1=T/tau1` and `x2=T/tau2`, the zero rate is

```text
z(0,T) = beta0
       + beta1 (1-exp(-x1))/x1
       + beta2 ((1-exp(-x1))/x1 - exp(-x1))
       + beta3 ((1-exp(-x2))/x2 - exp(-x2)).
```

The second curvature term permits an additional hump or trough. The discount
factor remains `P(0,T) = exp(-T z(0,T))`.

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
