# Rough SABR

A hybrid FFT constructs lognormal rough volatility. The spot has CEV elasticity and an absorbing Lamperti update below unit elasticity. At unit elasticity the dynamics recover rough Bergomi under the matching parameters.

## Model

<!-- model-dynamics -->

The CUDA implementation uses the normalized Gaussian Volterra kernel

```math
Y_t=\sqrt{2H}\int_0^t(t-s)^{H-1/2}\,\mathrm dW_s,
\qquad \mathrm{Var}(Y_t)=t^{2H},
```

and the convention in which `xi_0` is the initial log-return variance at
`S_0`,

```math
\alpha_t=\sqrt{\xi_0}S_0^{1-\beta}\exp\!\left(
\frac{\eta}{2}Y_t-\frac{\eta^2}{4}t^{2H}
\right),
```

```math
\mathrm dS_t=(r-q)S_t\,\mathrm dt
              +\alpha_t S_t^\beta\,\mathrm dZ_t,
\qquad \mathrm d\langle Z,W\rangle_t=\rho\,\mathrm dt.
```

<!-- /model-dynamics -->

Here `eta` is the log-variance volatility convention. Consequently `beta=1`
is pathwise identical to rough Bergomi with the same parameter row. For
`beta<1`, `dynamics.cuh` and `dynamics_impl.cuh` step the Lamperti coordinate

```math
L_t=\frac{S_t^{1-\beta}}{1-\beta},\qquad
\mathrm dL_t=(1-\beta)(r-q)L_t\,\mathrm dt+\alpha_t\,\mathrm dZ_t
-\frac{\beta\alpha_t^2}{2(1-\beta)L_t}\,\mathrm dt.
```

The discrete Lamperti proposal is absorbed at zero when it is non-positive;
once absorbed, the spot remains zero. For a positive proposal, the code
updates `log(S)` with `log1p` of the *relative* Lamperti increment. This
avoids the loss of float precision caused by reconstructing a large Lamperti
coordinate when `beta` is close to one. Absorption is a convention of this
time-stepping scheme; crossings within a step are not resolved.

## Parameters

| Symbol | Field | Meaning |
|---|---|---|
| S₀ | `spot` | Initial spot |
| r | `risk_free_rate` | Continuously compounded risk-free rate |
| q | `dividend_yield` | Continuous dividend yield |
| ξ₀ | `xi_0` | Initial variance per unit of squared spot |
| η | `eta` | Log-variance scale |
| H | `hurst_exponent` | Hurst exponent |
| ρ | `rho` | Spot and volatility Brownian correlation |
| β | `beta` | Spot elasticity |

## Numerical scheme

The implementation uses the shared kappa=1 hybrid discretization. The singular
current cell is evaluated directly and the stationary history is convolved by
FFT. After reconstruction, only the rough-SABR transformation and Lamperti
step are model-specific. Bounded path chunks keep workspace independent of the
total Monte Carlo path count.

> [!WARNING]
> The reported Monte Carlo standard errors measure sampling uncertainty only.
> At the published time step of 1/504 year, time discretization can materially
> affect prices and sensitivities, especially when H is small and η is large.
> To check convergence, refine the simulation grid while keeping the contract's
> observation dates fixed.

The model convention follows the rough-SABR formulation of Fukasawa and
Gatheral. There is no parameter conversion for `eta`: their log-variance
coefficient becomes `eta/2` in `alpha=sqrt(xi)`, which also preserves the
exact rough-Bergomi `beta=1` limit.

## References

- [Fukasawa and Gatheral, rough SABR dynamics](https://arxiv.org/abs/2105.05359)
- [Bennedsen, Lunde and Pakkanen, hybrid simulation](https://arxiv.org/abs/1507.03004)

## In this folder

- [parameters.hpp](parameters.hpp) — Define the model inputs.
- [dynamics.cuh](dynamics.cuh) · [dynamics_impl.cuh](dynamics_impl.cuh) — Define the simulation state and its transition.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [sample.cuh](sample.cuh) · [sample.cu](sample.cu) — Launch the model’s sample generator.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
- [sample_parameter_sampler.cuh](sample_parameter_sampler.cuh) — Draw model parameters on the GPU for sample generation.
- [volterra_fft_pricing.cuh](volterra_fft_pricing.cuh) — Generic rough-SABR binding for Gaussian-Volterra product policies.
- [volterra_fft_workspace.cuh](volterra_fft_workspace.cuh) — Public workspace planning shared by all rough-SABR FFT products.
