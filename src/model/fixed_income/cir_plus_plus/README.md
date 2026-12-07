# CIR++

A deterministic shift fits the CIR factor to the market curve. It rescales conditional bonds and bond options. The total short rate can be negative even though the stochastic factor stays nonnegative.

## Parameters

| Symbol | Field | Meaning |
|---|---|---|
| κ | `mean_reversion` | Mean-reversion coefficient |
| θ | `long_term_mean` | Long-run level of the CIR factor |
| σ | `volatility` | Square-root diffusion scale |
| y₀ | `initial_state` | Initial unshifted CIR factor |
| Pᴹ(0,T) | Separate curve | Initial market discount curve |

## Dynamics

<!-- model-dynamics -->

CIR++ fits an independent initial discount curve while retaining the exact
[CIR factor dynamics](../cir/README.md):

$$
r_t=y_t+\phi(t),\qquad
\mathrm{d}y_t=\kappa(\theta-y_t)\,\mathrm{d}t
              +\sigma\sqrt{y_t}\,\mathrm{d}W_t,\qquad y_0\geq0.
$$

The shift is $\phi(t)=f_M(0,t)-f_{CIR}(0,t)$, the difference between the market and unshifted CIR instantaneous forward rates.

Here `initial_state` is the factor `y0`, not the initial short rate.
The process parameters and domain checks are shared with CIR. The exact
noncentral-chi-square transition supports both Feller regimes. The factor stays nonnegative. The shifted rate may be negative.

<!-- /model-dynamics -->

Flat, Nelson–Siegel and Svensson supply the initial market curve. Neither the
parameter dataset nor the factor sampler owns a curve.

## Core formulas

Let $P_{CIR}(0,t)$ use the model's own initial factor. With market curve
$P_M(0,t)$, define

$$
\phi(t)=f_M(0,t)-f_{CIR}(0,t),\qquad
D_\phi(t,T)=\exp\left(-\int_t^T\phi(u)\,\mathrm{d}u\right)
=\frac{P_M(0,T)P_{CIR}(0,t)}{P_M(0,t)P_{CIR}(0,T)}.
$$

Conditional bonds and unit bond options follow directly:

$$
P_{++}(t,T;y)=D_\phi(t,T)P_{CIR}(t,T;y),\qquad P_{++}(0,T;y_0)=P_M(0,T),
$$

$$
V_{++}(t,S,T,K;y)
=D_\phi(t,T)\,V_{CIR}\!\left(t,S,T,\frac{K}{D_\phi(S,T)};y\right).
$$

The same scaling applies to calls and puts. Caplets/floorlets reuse their
bond-option identities; European swaptions reuse the shared Jamshidian engine.
The affine loading `B` and CIR option context are not duplicated.

See Brigo–Mercurio,
[On deterministic-shift extensions of short-rate models](https://www.ma.imperial.ac.uk/~dbrigo/detshiftrep.pdf),
equations (5)–(12).

## Integration

Bermudan swaptions reuse CIR's exact terminal-forward transitions under the
last-exercise bond measure and the common LSM engine. A deterministic shift
cancels from the normalized change-of-measure density. Only fitted conditional
bonds, exercise values and numeraire values differ. Exercise coefficients use
absolute dates: a fitted bond cannot be replaced by a time-zero bond with the
same tenor. No fine grid or simulated rate integral is introduced.

## Simulation reference

- [CIR factor transitions and simulation conventions](../cir/README.md)

## In this folder

- [parameters.hpp](parameters.hpp) — Define the model inputs.
- [dynamics.cuh](dynamics.cuh) — Connect the model to its simulation policy.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Load parameter rows from a dataset on the host.
- [fitted_analytics.cuh](fitted_analytics.cuh) · [fitted_analytics_impl.cuh](fitted_analytics_impl.cuh) — Evaluate conditional bond prices and rate-model quantities.
- [flat/](flat/) · [nelson_siegel/](nelson_siegel/) · [svensson/](svensson/) — Pricing and analytics for each supported initial curve.
- [correlated_dynamics.cuh](correlated_dynamics.cuh) — Use the model within a correlated multi-asset simulation.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [product/](product/) — Pricing entry points grouped by contract.
