# Schöbel–Zhu

Signed volatility reverts to a long-run level. Simulate its Gaussian endpoint and update log spot with the starting volatility and a correlated shock.

## Dynamics

<!-- model-dynamics -->

Under the risk-neutral measure,

```math
\frac{\mathrm dS_t}{S_t}
=(r-q)\,\mathrm dt+v_t\,\mathrm dW_t^S,
```

```math
\mathrm dv_t
=\kappa(\theta-v_t)\,\mathrm dt+\gamma\,\mathrm dW_t^v,
\qquad
\mathrm d\langle W^S,W^v\rangle_t=\rho\,\mathrm dt.
```

<!-- /model-dynamics -->

The volatility $`v_t`$ is a signed Gaussian Ornstein–Uhlenbeck state. Its exact
endpoint over an interval of length $`\Delta`$ is

```math
v_{t+\Delta}
=\theta+(v_t-\theta)e^{-\kappa\Delta}
+\gamma\sqrt{\frac{1-e^{-2\kappa\Delta}}{2\kappa}}\,Z_v,
\qquad Z_v\sim\mathcal N(0,1).
```

The implementation couples that endpoint to the interval Brownian increment
and advances $`\log S_t`$ by an Euler step using the left-end volatility.

| Symbol | Dataset field | Meaning |
|---:|---|---|
| $`S_0`$ | `spot` | Initial spot |
| $`r`$ | `risk_free_rate` | Risk-free rate |
| $`q`$ | `dividend_yield` | Dividend yield |
| $`v_0`$ | `initial_volatility` | Initial volatility |
| $`\kappa`$ | `mean_reversion` | Volatility mean reversion |
| $`\theta`$ | `long_run_volatility` | Long-run volatility |
| $`\gamma`$ | `volatility_of_volatility` | Volatility diffusion scale |
| $`\rho`$ | `correlation` | Brownian correlation |

The model follows [Schöbel and Zhu (1999)](https://doi.org/10.1023/A:1009803506170).

## Simulation reference

- [Gillespie, exact simulation of an Ornstein–Uhlenbeck process and its integral](https://doi.org/10.1103/PhysRevE.54.2084)

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
