# Constant rate

This policy discounts a multi-asset cash flow at a constant rate. It adds no Brownian driver to the correlation matrix.

```math
r_t=r,\qquad D(0,t)=\exp(-rt).
```

Time t is in years and r is a continuously compounded annual rate. For discounting conventions, see [Brigo and Mercurio, Interest Rate Models](https://doi.org/10.1007/978-3-540-34604-3).


## Parameters

| Symbol | Field | Meaning |
|---|---|---|
| r | `rate` | Constant short rate |

## In this folder

- [parameters.hpp](parameters.hpp) — Define the model inputs.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [correlated_dynamics.cuh](correlated_dynamics.cuh) — Use the model within a correlated multi-asset simulation.
