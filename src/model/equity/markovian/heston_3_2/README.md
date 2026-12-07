# Heston 3/2

The reciprocal of variance follows a square-root process. A Milstein step updates that reciprocal and floors it above zero. Log spot uses variance at the start of the step.

<!-- model-dynamics -->

```math
\frac{dS_t}{S_t}=(r-q)dt+\sqrt{V_t}\,dW_t^S,\qquad dV_t=\kappa V_t(\theta-V_t)dt+\nu V_t^{3/2}dW_t^V,\quad d\langle W^S,W^V\rangle_t=\rho\,dt.
```

<!-- /model-dynamics -->

The [parameter definition](parameters.hpp) gives the model inputs. The [transition implementation](dynamics_impl.cuh) shows how the state advances.

## Parameters

| Symbol | Field | Meaning |
|---|---|---|
| S₀ | `spot` | Initial spot |
| r | `risk_free_rate` | Continuously compounded risk-free rate |
| q | `dividend_yield` | Continuous dividend yield |
| V₀ | `initial_variance` | Initial variance |
| κ | `mean_reversion` | Mean-reversion coefficient |
| θ | `long_run_variance` | Variance drift target |
| ν | `volatility_of_variance` | Variance diffusion scale |
| ρ | `rho` | Spot and volatility Brownian correlation |

## References

- [Baldeaux, the 3/2 variance model and its reciprocal](https://arxiv.org/abs/1105.3297)
- [Higham, Euler–Maruyama and Milstein discretizations](https://doi.org/10.1137/S0036144500378302)

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
