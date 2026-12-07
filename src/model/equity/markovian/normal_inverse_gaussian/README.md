# Normal inverse Gaussian

An inverse-Gaussian clock sets the mean and variance of a conditional normal return. The exponential moment fixes the drift of the stock.

## Dynamics

<!-- model-dynamics -->

Let $`W`$ be a Brownian motion and $`G`$ an independent
inverse-Gaussian subordinator. Define

```math
\gamma=\sqrt{\alpha^2-\beta^2},
\qquad
G_\Delta\sim
\mathrm{IG}\!\left(
\frac{\delta\Delta}{\gamma},
(\delta\Delta)^2
\right),
```

where the two inverse-Gaussian arguments are its mean and shape. For
$`Z\sim\mathcal N(0,1)`$ independent of $`G_\Delta`$, the exact log-price
increment is

```math
\log S_{t+\Delta}
=\log S_t+(r-q+\omega)\Delta
+\beta G_\Delta+\sqrt{G_\Delta}\,Z,
```

with martingale correction

```math
\omega
=\delta\left(
\sqrt{\alpha^2-(\beta+1)^2}
-\sqrt{\alpha^2-\beta^2}
\right).
```

The admissibility condition is $`\alpha\gt |\beta+1|`$.

<!-- /model-dynamics -->

The state is $`\log S_t`$ and exact independent increments are sampled directly
between requested dates.

| Symbol | Dataset field | Meaning |
|---:|---|---|
| $`S_0`$ | `spot` | Initial spot |
| $`r`$ | `risk_free_rate` | Risk-free rate |
| $`q`$ | `dividend_yield` | Dividend yield |
| $`\alpha`$ | `alpha` | Tail parameter |
| $`\beta`$ | `beta` | Asymmetry parameter |
| $`\delta`$ | `delta` | Scale parameter |

The model follows [Barndorff-Nielsen (1997)](https://doi.org/10.1111/1467-9469.00045).

## Simulation reference

- [Michael, Schucany and Haas, inverse-Gaussian sampling](https://doi.org/10.1080/00031305.1976.10479147)

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
