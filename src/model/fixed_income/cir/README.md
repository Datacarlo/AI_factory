# Cox–Ingersoll–Ross (CIR)

The nonnegative square-root factor has an exact scaled noncentral chi-square transition. On risk-neutral fixed grids the rate integral uses trapezoids. The correlated multi-asset rate instead uses full-truncation Euler with the shared Brownian shock.

## Dynamics

<!-- model-dynamics -->

The short rate follows the square-root diffusion

```math
\mathrm dr_t
=\kappa(\theta-r_t)\,\mathrm dt
+\sigma\sqrt{r_t}\,\mathrm dW_t,
\qquad r_0\geq0,
```

<!-- /model-dynamics -->

where $`W`$ is a standard Brownian motion, $`\kappa\gt 0`$ is the mean-reversion
speed, $`\theta\gt 0`$ is the long-run rate, and $`\sigma\gt 0`$ is the volatility.

For an interval of length $`\Delta`$, define

```math
c_\Delta
=\frac{\sigma^2(1-e^{-\kappa\Delta})}{4\kappa},
\qquad
d=\frac{4\kappa\theta}{\sigma^2},
\qquad
\lambda_\Delta
=\frac{e^{-\kappa\Delta}r_t}{c_\Delta}.
```

If $`\chi'^2_d(\lambda)`$ denotes a non-central chi-square variable with $`d`$
degrees of freedom and noncentrality $`\lambda`$, then

```math
r_{t+\Delta}
=c_\Delta X,
\qquad
X\sim\chi'^2_d(\lambda_\Delta).
```

This exact transition preserves non-negativity and remains valid on either
side of the Feller condition $`2\kappa\theta\geq\sigma^2`$.

For fixed-step Monte Carlo paths, define the accumulated short rate by

```math
I_t=\int_0^t r_u\,\mathrm du.
```

Each rate endpoint is simulated with the exact transition above, while the
integral is accumulated with the trapezoidal rule

```math
I_{t+\Delta}
\approx I_t+\frac{\Delta}{2}(r_t+r_{t+\Delta}).
```

This joint approximation is not used by the Bermudan pricer. Finite-precision
sampling errors can accumulate over many short steps, so refinement alone does
not guarantee a more accurate GPU price.

| Symbol | Dataset field | Meaning |
|---:|---|---|
| $`r_0`$ | `initial_state` | Initial short rate |
| $`\kappa`$ | `mean_reversion` | Mean-reversion speed |
| $`\theta`$ | `long_term_mean` | Long-run rate |
| $`\sigma`$ | `volatility` | Volatility |

The model follows [Cox, Ingersoll, and Ross (1985)](https://doi.org/10.2307/1911242).

## Core formulas

Let $`\tau=T-t`$ and define

```math
\gamma=\sqrt{\kappa^2+2\sigma^2}.
```

The zero-coupon bond is exponential-affine:

```math
P(t,T)=A(t,T)e^{-B(t,T)r_t},
```

with

```math
B(t,T)
=\frac{2(e^{\gamma\tau}-1)}
{(\gamma+\kappa)(e^{\gamma\tau}-1)+2\gamma},
```

```math
A(t,T)
=\left[
\frac{2\gamma e^{(\kappa+\gamma)\tau/2}}
{(\gamma+\kappa)(e^{\gamma\tau}-1)+2\gamma}
\right]^{2\kappa\theta/\sigma^2}.
```

For an accumulated short-rate integral
$`I_t=\int_0^t r_u\,\mathrm du`$, define

```math
D(0,t)=e^{-I_t}.
```

Shared rate and swap identities: [fixed-income rate reference](../../../fixed_income/fixed-income-rate-identities-reference.md).

### Correlated multi-asset rate

`CorrelatedRatePolicy` uses full-truncation Euler driven by the shared CIR
Brownian factor: the auxiliary rate may be negative, while drift/diffusion
coefficients and the observed short rate use its positive part. The discount
integral uses the trapezoidal rule on the observed rate. This is a time-discrete
approximation, distinct from the exact transitions used by standalone CIR
pricing. The earlier projected-Euler multi-asset outputs were withdrawn;
new generations use this scheme.

## Simulation reference

- [Lord, Koekkoek and van Dijk, full truncation for square-root diffusions](https://papers.tinbergen.nl/06046.pdf) (correlated multi-asset path).

## In this folder

- [parameters.hpp](parameters.hpp) · [parameter_domain.hpp](parameter_domain.hpp) — Define the parameters and their admissible values.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [analytics.cuh](analytics.cuh) · [analytics_impl.cuh](analytics_impl.cuh) — Evaluate conditional bond prices and rate-model quantities.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [correlated_dynamics.cuh](correlated_dynamics.cuh) — Use the model within a correlated multi-asset simulation.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [forward_measure.cuh](forward_measure.cuh) · [forward_measure_impl.cuh](forward_measure_impl.cuh) — Public CIR terminal-forward dynamics and bond-numeraire analytics policies.
- [parameter_row.hpp](parameter_row.hpp) — Shared parameter-row parsing and domain checks for a CIR factor (standalone or shifted).
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
