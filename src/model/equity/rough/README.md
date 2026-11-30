# Rough equity models

These models retain volatility history. The Hurst exponent controls the short-time behaviour of the memory kernel. The pricing recipe identifies the approximation used.

## In this folder

**[Rough Bergomi](rough_bergomi/README.md)** — Exponentiate a Gaussian Volterra factor to obtain variance. A hybrid scheme integrates the singular current cell and convolves older shocks by FFT. Log spot uses the previous variance.

**[Log-modulated rough Bergomi](log_modulated_rough_bergomi/README.md)** — Logarithmic modulation changes the Volterra kernel near zero. The hybrid FFT uses that kernel and its variance correction in the exponential volatility map.

**[Rough SABR](rough_sabr/README.md)** — A hybrid FFT constructs lognormal rough volatility. The spot has CEV elasticity and an absorbing Lamperti update below unit elasticity. At unit elasticity the dynamics recover rough Bergomi under the matching parameters.

**[Rough Stein–Stein](rough_stein_stein/README.md)** — A fractional resolvent gives signed Gaussian volatility. Its initial value and long-run level are independent inputs. A hybrid FFT computes the stochastic convolution. The spot uses the previous volatility and a correlated Brownian increment.

**[Rough Heston](rough_heston/README.md)** — Single-asset pricing approximates the fractional kernel by a positive sum of exponentials. The resulting variance factors carry the memory forward. The experimental causal FFT scheme truncates negative raw variance in its coefficients and can have material grid bias.

**[Quadratic rough Heston](quadratic_rough_heston/README.md)** — Variance is a floor plus a positive multiple of the squared distance of a feedback factor from its shift. The same Brownian shock drives spot and feedback. Single-asset pricing uses a finite-factor lift. Correlated multi-asset pricing uses causal convolution.

- [hybrid_multi_asset.cuh](hybrid_multi_asset.cuh) — The four Gaussian-Volterra equity models share the same correlated FFT scan.
