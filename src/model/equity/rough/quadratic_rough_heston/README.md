# Quadratic rough Heston

Variance is a floor plus a positive multiple of the squared distance of a feedback factor from its shift. The same Brownian shock drives spot and feedback. Single-asset pricing uses a finite-factor lift. Correlated multi-asset pricing uses causal convolution.

<!-- model-dynamics -->

```math
K(u)=\frac{u^{H-1/2}}{\Gamma(H+1/2)},\quad Z_t=Z_0+\int_0^t K(t-s)\lambda\left[-Z_s\,ds+\eta\sqrt{V_s}\,dW_s\right],
\qquad V_t=a(Z_t-b)^2+c,\quad dS_t/S_t=(r-q)dt+\sqrt{V_t}\,dW_t.
```

<!-- /model-dynamics -->

On the causal grid the stochastic update uses the square root of the current variance. A bounded adjustment controls large feedback increments. See the [causal step](causal_fft_dynamics.cuh) and [lift preparation](markovian_n_factor_preparation.hpp).

The [parameter definition](parameters.hpp) gives the model inputs. The [transition implementation](dynamics_impl.cuh) shows how the state advances.

## Parameters

| Symbol | Field | Meaning |
|---|---|---|
| S₀ | `spot` | Initial spot |
| r | `risk_free_rate` | Continuously compounded risk-free rate |
| q | `dividend_yield` | Continuous dividend yield |
| Z₀ | `initial_feedback` | Initial feedback state |
| a | `quadratic_scale` | Quadratic variance coefficient |
| b | `quadratic_shift` | Feedback level at minimum variance |
| c | `variance_floor` | Minimum variance |
| λ | `feedback_rate` | Feedback mean-reversion coefficient |
| η | `feedback_volatility` | Feedback diffusion multiplier inside the λ term |
| H | `hurst_exponent` | Hurst exponent |

## References

- [Gatheral, Jusselin and Rosenbaum, quadratic rough Heston](https://arxiv.org/abs/2001.01789)
- For the exponential-kernel approximation used in the lift, see [Abi Jaber and El Euch, multi-factor approximation](https://arxiv.org/abs/1801.10359). The bounded feedback step is a project discretization.

## In this folder

- [parameters.hpp](parameters.hpp) — Define the model inputs.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [causal_fft_dynamics.cuh](causal_fft_dynamics.cuh) — Model update for the causal Volterra simulation.
- [markovian_n_factor_preparation.hpp](markovian_n_factor_preparation.hpp) — Prepare the coefficients of the finite-factor lift.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [causal_fft_pricing.cuh](causal_fft_pricing.cuh) — Product-generic causal FFT binding for quadratic rough Heston.
- [markovian_n_factor_pricing.cuh](markovian_n_factor_pricing.cuh) — Shared prepared N-factor Monte Carlo composition used by quadratic rough Heston products.
- [sample_device_preparation.cuh](sample_device_preparation.cuh) — Device preparation of one sampled quadratic rough-Heston parameter row.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
