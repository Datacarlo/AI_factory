# SABR

The volatility coefficient has an exact lognormal update. The spot uses an absorbing Lamperti step, with a log-spot branch near unit elasticity. Initial relative volatility sets the dimensional coefficient through the initial spot.

<!-- model-dynamics -->

```math
dS_t=(r-q)S_t\,dt+\alpha_t S_t^\beta dW^S_t,\qquad d\alpha_t=\nu\alpha_t\,dW_t^\alpha,\quad d\langle W^S,W^\alpha\rangle_t=\rho\,dt.
```

Set $\alpha_0=$ `initial_volatility` $\times S_0^{1-\beta}$. The spot diffusion coefficient at time $t$ is $\alpha_t S_t^\beta$. Thus its initial volatility per unit of spot is exactly the relative volatility in the dataset. Holding that input fixed while bumping spot also changes α₀ when β differs from one.

<!-- /model-dynamics -->

The [parameter definition](parameters.hpp) gives the model inputs. The [transition implementation](dynamics_impl.cuh) shows how the state advances.

## Parameters

| Symbol | Field | Meaning |
|---|---|---|
| S₀ | `spot` | Initial spot |
| r | `risk_free_rate` | Continuously compounded risk-free rate |
| q | `dividend_yield` | Continuous dividend yield |
| $\alpha_0/S_0^{1-\beta}$ | `initial_volatility` | Initial volatility per unit of spot |
| ν | `volatility_of_volatility` | Volatility diffusion scale |
| ρ | `rho` | Spot and volatility Brownian correlation |
| β | `beta` | Spot elasticity |

## References

- [Hagan, Kumar, Lesniewski and Woodward, SABR dynamics](https://lesniewski.us/papers/published/ManagingSmileRisk.pdf)
- The equity implementation includes carry and advances the [Lamperti spot coordinate](dynamics_impl.cuh).

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [price_delta_dynamics.cuh](price_delta_dynamics.cuh) · [price_delta_dynamics_impl.cuh](price_delta_dynamics_impl.cuh) — Public three-state SABR interface preserving normalized initial volatility under spot bumps.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
