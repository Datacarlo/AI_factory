# Rough Stein–Stein

A fractional resolvent gives signed Gaussian volatility. Its initial value and long-run level are independent inputs. A hybrid FFT computes the stochastic convolution. The spot uses the previous volatility and a correlated Brownian increment.

<!-- model-dynamics -->

```math
K(u)=\sqrt{2H}\,u^{H-1/2},\qquad X_t=X_0+\int_0^t K(t-s)\left[\kappa(\theta-X_s)\,ds+\nu\,dW_s\right],
\qquad dS_t/S_t=(r-q)dt+X_t\,dZ_t,\quad d\langle W,Z\rangle_t=\rho\,dt.
```

<!-- /model-dynamics -->

X can have either sign. At issue its mean is X₀. When X₀ differs from θ, the mean relaxes towards θ through the fractional resolvent. The FFT uses this same resolvent for the Gaussian convolution. [Kernel and mean response](../../../../volterra/fractional_resolvent_hybrid_kernel.cuh).

For the Gaussian Volterra specification, see [Abi Jaber, Hainaut and Motte](https://arxiv.org/abs/2503.01716).

The [parameter definition](parameters.hpp) gives the model inputs. The [transition implementation](dynamics_impl.cuh) shows how the state advances.

## Parameters

| Symbol | Field | Meaning |
|---|---|---|
| S₀ | `spot` | Initial spot |
| r | `risk_free_rate` | Continuously compounded risk-free rate |
| q | `dividend_yield` | Continuous dividend yield |
| θ | `volatility_level` | Long-run level of signed volatility |
| κ | `mean_reversion` | Mean-reversion coefficient |
| ν | `volatility_of_volatility` | Volatility diffusion scale |
| H | `hurst_exponent` | Hurst exponent |
| ρ | `rho` | Spot and volatility Brownian correlation |
| X₀ | `initial_volatility` | Initial signed volatility |

## Simulation reference

- [Bennedsen, Lunde and Pakkanen, hybrid simulation](https://arxiv.org/abs/1507.03004)

## In this folder

- [parameters.hpp](parameters.hpp) — Define the model inputs.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
- [volterra_fft_pricing.cuh](volterra_fft_pricing.cuh) — Shared Volterra FFT pricing composition used by rough Stein--Stein products.
- [volterra_fft_workspace.cuh](volterra_fft_workspace.cuh) — Workspace sizing and ownership helpers for rough Stein--Stein FFT pricing.
