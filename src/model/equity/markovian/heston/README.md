# Heston

Square-root variance drives the spot. The quadratic-exponential scheme matches conditional variance moments and includes a martingale correction for the stock (QE-M).

## Dynamics

<!-- model-dynamics -->

Under the risk-neutral measure,

```math
\frac{\mathrm dS_t}{S_t}
=(r-q)\,\mathrm dt+\sqrt{v_t}\,\mathrm dW_t^S,
```

```math
\mathrm dv_t
=\kappa(\theta-v_t)\,\mathrm dt
+\gamma\sqrt{v_t}\,\mathrm dW_t^v,
\qquad
\mathrm d\langle W^S,W^v\rangle_t=\rho\,\mathrm dt.
```

<!-- /model-dynamics -->

Here $`v_t`$ is the instantaneous variance, $`\kappa`$ its mean-reversion speed,
$`\theta`$ its long-run level, $`\gamma`$ its volatility, and $`\rho`$ the
instantaneous Brownian correlation. The state is $`(\log S_t,v_t)`$ and is
simulated with the QE-M scheme.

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

The model follows [Heston (1993)](https://doi.org/10.1093/rfs/6.2.327); simulation uses the QE-M scheme of [Andersen (2008)](https://doi.org/10.21314/JCF.2008.189).

## Correlated multi-asset transition

The multi-asset adapter uses the variance normal from the joint Brownian
correlation matrix in both QE branches. In the exponential branch,
$`U=\Phi(Z_v)`$; the inverse is evaluated using a stable normal log-survival
function, without clipping the Gaussian tail. Bates reuses this adapter.
The single-asset transition retains its existing independent QE uniform and
Philox replay convention.

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
