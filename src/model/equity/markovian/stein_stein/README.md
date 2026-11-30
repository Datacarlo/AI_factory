# Stein–Stein (historical implementation)

This historical implementation uses signed volatility that reverts to zero. The active Markovian catalogue offers [Schöbel–Zhu](../schobel_zhu/README.md), with a separate long-run volatility level.

```math
dX_t=-\kappa X_t\,dt+\nu\,dW_t,\quad dS_t/S_t=(r-q)dt+X_t\,dZ_t,\quad d\langle W,Z\rangle_t=\rho\,dt.
```

The volatility endpoint is sampled from its exact OU transition. Log spot uses X at the start of the interval. The implementation allows correlated shocks. The historical independent-shock specification corresponds to ρ = 0 within this zero-level subfamily.


## Parameters

| Symbol | Field | Meaning |
|---|---|---|
| S₀ | `spot` | Initial spot |
| r | `risk_free_rate` | Continuously compounded risk-free rate |
| q | `dividend_yield` | Continuous dividend yield |
| X₀ | `initial_volatility` | Initial signed volatility |
| κ | `mean_reversion` | Mean-reversion coefficient |
| ν | `volatility_of_volatility` | Volatility diffusion scale |
| ρ | `rho` | Spot and volatility Brownian correlation |

## References

- [Stein and Stein, stochastic volatility](https://doi.org/10.1093/rfs/4.4.727)
- [Schöbel and Zhu, correlated Gaussian volatility](https://doi.org/10.1023/A:1009803506170)

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
