# Black–Scholes

Constant volatility gives an exact lognormal spot transition. A European vanilla option also has an analytical price.

## Dynamics

<!-- model-dynamics -->

Under the risk-neutral measure, the spot follows

```math
\frac{\mathrm dS_t}{S_t}=(r-q)\,\mathrm dt+\sigma\,\mathrm dW_t,
\qquad S_0\gt 0,
```

<!-- /model-dynamics -->

where $`W`$ is a standard Brownian motion, $`r`$ is the constant risk-free rate,
$`q`$ is the constant dividend yield, and $`\sigma`$ is the constant volatility.
Over an interval of length $`\Delta`$,

```math
\log S_{t+\Delta}
=\log S_t+\left(r-q-\frac{\sigma^2}{2}\right)\Delta
+\sigma\sqrt{\Delta}\,Z,
\qquad Z\sim\mathcal N(0,1).
```

The transition is exact at every requested observation date and the simulated
state is $`\log S_t`$.

| Symbol | Dataset field | Meaning |
|---:|---|---|
| $`S_0`$ | `spot` | Initial spot |
| $`r`$ | `risk_free_rate` | Risk-free rate |
| $`q`$ | `dividend_yield` | Dividend yield |
| $`\sigma`$ | `volatility` | Volatility |

The model follows [Black and Scholes (1973)](https://doi.org/10.1086/260062).

Use the Gaussian log-return increment directly between observation dates. [CUDA transition](dynamics_impl.cuh) · [Glasserman, *Monte Carlo Methods in Financial Engineering*, generating sample paths](https://doi.org/10.1007/978-0-387-21617-1).

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [analytics.cuh](analytics.cuh) · [analytics_impl.cuh](analytics_impl.cuh) — Evaluate conditional bond prices and rate-model quantities.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
