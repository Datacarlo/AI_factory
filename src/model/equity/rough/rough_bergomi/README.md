# Rough Bergomi

Exponentiate a Gaussian Volterra factor to obtain variance. A hybrid scheme integrates the singular current cell and convolves older shocks by FFT. Log spot uses the previous variance.

## Model

<!-- model-dynamics -->

For correlated Brownian motions `W` and `Z`, the implementation uses

```math
Y_t=\sqrt{2H}\int_0^t(t-s)^{H-1/2}\,\mathrm dW_s,
\qquad \mathrm{Var}(Y_t)=t^{2H},
```

```math
v_t=\xi_0\exp\!\left(\eta Y_t-\frac{\eta^2}{2}t^{2H}\right),
```

```math
\frac{\mathrm dS_t}{S_t}=(r-q)\,\mathrm dt+\sqrt{v_t}\,\mathrm dZ_t,
\qquad \mathrm d\langle Z,W\rangle_t=\rho\,\mathrm dt.
```

<!-- /model-dynamics -->

## Parameters

| Symbol | Field | Meaning |
|---|---|---|
| S₀ | `spot` | Initial spot |
| r | `risk_free_rate` | Continuously compounded risk-free rate |
| q | `dividend_yield` | Continuous dividend yield |
| ξ₀ | `xi_0` | Flat initial forward variance |
| η | `eta` | Log-variance scale |
| H | `hurst_exponent` | Hurst exponent |
| ρ | `rho` | Spot and volatility Brownian correlation |

## Numerical scheme

The production implementation uses the kappa=1 hybrid scheme evaluated by the
common cuFFTDx engine. The singular current cell is evaluated directly; the
stationary contribution of earlier cells is a linear convolution evaluated by
FFT. The inverse convolution is consumed in bounded path chunks, so workspace
size is independent of the total Monte Carlo path count.

The model and hybrid discretization are described by [Bayer, Friz and Gatheral](https://doi.org/10.1080/14697688.2015.1099717) and [Bennedsen, Lunde and Pakkanen, hybrid simulation](https://arxiv.org/abs/1507.03004).

## Several correlated rough assets

The multi-asset hybrid engine correlates both the Brownian cell averages and
the conditional residuals of the singular cell. For two fractional kernels
with Hurst exponents `H_i,H_j < 1/2`, the residual correlation is
`rho_ij * 2*sqrt(H_i*H_j)/(H_i+H_j)`. Using independent residuals would preserve
each marginal variance but understate the joint covariance. The small residual
Cholesky is prepared from the selected model rows and the global correlation
matrix; its normals use a separate Philox domain. A single Gaussian rough
factor retains its existing auxiliary stream.

Joint residuals are currently supported for fractional power kernels (rough
Bergomi and rough SABR). Combining several Gaussian rough factors that include
a resolvent or log-modulated kernel is rejected until their cross-kernel
singular-cell integrals are implemented. Causal feedback factors do not need
these Gaussian bridge residuals.

## In this folder

- [parameters.hpp](parameters.hpp) — Define the model inputs.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
- [volterra_fft_pricing.cuh](volterra_fft_pricing.cuh) — Generic rough-Bergomi binding for Gaussian-Volterra product policies.
- [volterra_fft_workspace.cuh](volterra_fft_workspace.cuh) — Public workspace planning shared by all rough-Bergomi FFT products.
