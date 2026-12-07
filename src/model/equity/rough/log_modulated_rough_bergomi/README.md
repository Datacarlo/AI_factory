# Log-modulated rough Bergomi

Logarithmic modulation changes the Volterra kernel near zero. The hybrid FFT uses that kernel and its variance correction in the exponential volatility map.

<!-- model-dynamics -->

```math
K(u)=C\,u^{H-1/2}\max\{\zeta\log(1/u),1\}^{-p},\quad \int_0^1 K(u)^2\,du=1,\quad Y_t=\int_0^t K(t-s)\,dW_s,
\qquad V_t=\xi_0\exp\left(\eta Y_t-\tfrac12\eta^2\mathrm{Var}(Y_t)\right).
```

```math
\frac{\mathrm dS_t}{S_t}=(r-q)\,\mathrm dt+\sqrt{V_t}\,\mathrm dZ_t,
\qquad \mathrm d\langle Z,W\rangle_t=\rho\,\mathrm dt.
```

<!-- /model-dynamics -->

The log-variance correction uses the variance of the Gaussian driver on the pricing grid. Spot has drift r − q and diffusion √V per unit of spot. Its Brownian increment has correlation ρ with the driver of Y. [Normalized kernel](../../../../volterra/log_modulated_hybrid_kernel.cuh).

The [parameter definition](parameters.hpp) gives the model inputs. The [transition implementation](dynamics_impl.cuh) shows how the state advances.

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
| ζ | `log_modulation_scale` | Logarithmic scale |
| p | `log_modulation_power` | Logarithmic power |

## References

- [Bayer, Harang and Pigato, log-modulated rough volatility](https://arxiv.org/abs/2008.03204)
- [Bennedsen, Lunde and Pakkanen, hybrid simulation](https://arxiv.org/abs/1507.03004)

## In this folder

- [parameters.hpp](parameters.hpp) — Define the model inputs.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
- [volterra_fft_pricing.cuh](volterra_fft_pricing.cuh) — Shared Volterra FFT pricing composition used by log-modulated rough Bergomi products.
- [volterra_fft_workspace.cuh](volterra_fft_workspace.cuh) — Workspace sizing and ownership helpers for log-modulated rough Bergomi FFT pricing.
