# CEV

Volatility depends on spot through an elasticity exponent. The Milstein step retains the local-volatility correction and absorbs the spot at zero.

## Dynamics

<!-- model-dynamics -->

Under the risk-neutral measure, the spot follows

```math
\mathrm dS_t=(r-q)S_t\,\mathrm dt+\sigma S_t^\beta\,\mathrm dW_t,
\qquad S_0\gt 0.
```

Zero is absorbing.

<!-- /model-dynamics -->

Here $`W`$ is a standard Brownian motion, $`r`$ is the risk-free rate, $`q`$ is the
dividend yield, $`\sigma`$ is the local-volatility scale, and $`\beta`$ is the
elasticity exponent.

For the grid $`t_n=n\Delta`$, let $`Z_n\sim\mathcal N(0,1)`$ be independent. The
absorbed Milstein step is

```math
\widetilde S_{n+1}
=S_n+(r-q)S_n\Delta+\sigma S_n^\beta\sqrt{\Delta}\,Z_n
+\frac{\beta\sigma^2}{2}S_n^{2\beta-1}\Delta(Z_n^2-1),
```

```math
S_{n+1}=\max(\widetilde S_{n+1},0).
```

| Symbol | Dataset field | Meaning |
|---:|---|---|
| $`S_0`$ | `spot` | Initial spot |
| $`r`$ | `risk_free_rate` | Risk-free rate |
| $`q`$ | `dividend_yield` | Dividend yield |
| $`\sigma`$ | `sigma` | Local-volatility scale |
| $`\beta`$ | `beta` | Elasticity exponent |

The model follows [Cox and Ross (1976)](https://doi.org/10.1016/0304-405X(76)90023-4).

## Simulation reference

- [Higham, Euler–Maruyama and Milstein discretizations](https://doi.org/10.1137/S0036144500378302)

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [price_delta_dynamics.cuh](price_delta_dynamics.cuh) · [price_delta_dynamics_impl.cuh](price_delta_dynamics_impl.cuh) — Public three-state CEV dynamics interface for common-innovation spot bumping.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
