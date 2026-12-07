# Flat curve

`FlatCurveParameters` stores one continuously compounded rate. It determines both the forward rate and the discount factor.

```math
z(0,T)=f(0,T)=r,\qquad P(0,T)=\exp(-rT).
```

A change in the flat rate moves the whole initial yield curve in parallel. A fitted short-rate model has a separate stochastic factor. Negative flat rates are valid.

## Parameters

| Symbol | Dataset field | Meaning |
|---|---|---|
| $r$ | `rate` | Continuously compounded zero rate |

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [term_structure.cuh](term_structure.cuh) · [term_structure_impl.cuh](term_structure_impl.cuh) — Evaluate the curve at a requested maturity.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
