# Bates

Heston QE-M supplies the diffusion. A Poisson count determines the number of lognormal jumps. Conditional on that count, their total log size is Gaussian. The drift compensates the jumps.

## Dynamics

<!-- model-dynamics -->

Bates combines the Heston variance process with independent lognormal jumps:

```math
\frac{\mathrm dS_t}{S_{t^-}}
=\left(r-q-\lambda\kappa_J\right)\mathrm dt
+\sqrt{v_t}\,\mathrm dW_t^S
+\left(e^Y-1\right)\mathrm dN_t,
```

```math
\mathrm dv_t
=\kappa(\theta-v_t)\,\mathrm dt
+\gamma\sqrt{v_t}\,\mathrm dW_t^v,
\qquad
\mathrm d\langle W^S,W^v\rangle_t=\rho\,\mathrm dt.
```

The Poisson process $`N`$ has intensity $`\lambda`$ and is independent of the
Brownian motions. Jump log-sizes satisfy

```math
Y\sim\mathcal N(\mu_J,\sigma_J^2),
\qquad
\kappa_J=\mathbb E[e^Y-1]
=e^{\mu_J+\sigma_J^2/2}-1.
```

<!-- /model-dynamics -->

Over an interval of length $`\Delta`$, the jump count satisfies
$`N_\Delta\sim\mathrm{Poisson}(\lambda\Delta)`$. Conditional on
$`N_\Delta=n`$, the total log jump is normal with mean $`n\mu_J`$ and variance
$`n\sigma_J^2`$. The Heston component uses QE-M; the jump sum is exact at
observation boundaries.

| Symbol | Dataset field | Meaning |
|---:|---|---|
| $`S_0`$ | `spot` | Initial spot |
| $`r`$ | `risk_free_rate` | Risk-free rate |
| $`q`$ | `dividend_yield` | Dividend yield |
| $`v_0`$ | `initial_variance` | Initial variance |
| $`\kappa`$ | `kappa` | Variance mean reversion |
| $`\theta`$ | `theta` | Long-run variance |
| $`\gamma`$ | `gamma` | Volatility of variance |
| $`\rho`$ | `rho` | Brownian correlation |
| $`\lambda`$ | `jump_intensity` | Jump intensity |
| $`\mu_J`$ | `jump_log_mean` | Mean log jump |
| $`\sigma_J`$ | `jump_log_volatility` | Log-jump volatility |

The model follows [Bates (1996)](https://doi.org/10.1093/rfs/9.1.69).


## Correlated multi-asset innovations

The continuous component uses the [correlated Heston QE-M adapter](../heston/README.md#correlated-multi-asset-transition).
Brownian normals belong to the common correlated factor stream. Jump counts
and Gaussian marks use separate Philox substreams within each asset/step:
Poisson rejection never advances the mark sequence or another asset's driver.
Single-asset simulation and its source addresses are unchanged.

## Simulation reference

- [Andersen, quadratic-exponential simulation](https://doi.org/10.21314/JCF.2008.189)

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
