# Vasicek

The Gaussian short rate reverts to a free long-run level. Joint simulation of the endpoint and integral gives the discount over an interval.

## Dynamics

<!-- model-dynamics -->

The short rate follows

```math
\mathrm dr_t=a(b-r_t)\,\mathrm dt+\sigma\,\mathrm dW_t,
\qquad r_0\in\mathbb R,
```

<!-- /model-dynamics -->

where $`W`$ is a standard Brownian motion, $`a\gt 0`$ is the mean-reversion speed,
$`b`$ is the long-run rate, and $`\sigma\gt 0`$ is the volatility. Over an interval
of length $`\Delta`$,

```math
r_{t+\Delta}
=b+(r_t-b)e^{-a\Delta}
+\sigma\sqrt{\frac{1-e^{-2a\Delta}}{2a}}\,Z,
\qquad Z\sim\mathcal N(0,1).
```

The endpoint and the joint law of the endpoint with the rate integral are
simulated exactly.

| Symbol | Dataset field | Meaning |
|---:|---|---|
| $`r_0`$ | `initial_state` | Initial short rate |
| $`a`$ | `mean_reversion` | Mean-reversion speed |
| $`b`$ | `long_term_mean` | Long-run rate |
| $`\sigma`$ | `volatility` | Volatility |

The model follows [Vasicek (1977)](https://doi.org/10.1016/0304-405X(77)90016-2).

## Core formulas

Let $`\tau=T-t`$. Define

```math
B(t,T)=\frac{1-e^{-a\tau}}{a},
```

and the conditional variance of the future rate integral

```math
v_I(t,T)
=\frac{\sigma^2}{a^2}
\left[
\tau-\frac{2(1-e^{-a\tau})}{a}
+\frac{1-e^{-2a\tau}}{2a}
\right].
```

The zero-coupon bond is

```math
P(t,T)=A(t,T)e^{-B(t,T)r_t},
```

```math
\log A(t,T)
=\frac{1}{2}v_I(t,T)-b[\tau-B(t,T)].
```

For the accumulated integral $`I_t=\int_0^t r_u\,\mathrm du`$, define

```math
D(0,t)=e^{-I_t}.
```

Shared rate and swap identities: [fixed-income rate reference](../../../fixed_income/fixed-income-rate-identities-reference.md).

## Simulation reference

- [Gillespie, exact simulation of an Ornstein–Uhlenbeck process and its integral](https://doi.org/10.1103/PhysRevE.54.2084)

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [analytics.cuh](analytics.cuh) · [analytics_impl.cuh](analytics_impl.cuh) — Evaluate conditional bond prices and rate-model quantities.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [correlated_dynamics.cuh](correlated_dynamics.cuh) — Use the model within a correlated multi-asset simulation.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
