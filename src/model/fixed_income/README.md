# Interest rate models

The short rate determines the path discount. A curve-fitted model adds a deterministic shift so its initial bond prices match the selected market curve.

## In this folder

**[Ornstein–Uhlenbeck](ornstein_uhlenbeck/README.md)** — A Gaussian short rate reverts to zero. The rate and its time integral have an exact joint Gaussian transition.

**[Vasicek](vasicek/README.md)** — The Gaussian short rate reverts to a free long-run level. Joint simulation of the endpoint and integral gives the discount over an interval.

**[Cox–Ingersoll–Ross (CIR)](cir/README.md)** — The nonnegative square-root factor has an exact scaled noncentral chi-square transition. On risk-neutral fixed grids the rate integral uses trapezoids. The correlated multi-asset rate instead uses full-truncation Euler with the shared Brownian shock.

**[G2](g2/README.md)** — Two correlated Gaussian factors sum to the short rate. The factors and the accumulated rate have a joint Gaussian transition. European swaptions use terminal Monte Carlo.

**[Hull–White](hull_white/README.md)** — A deterministic shift fits one Gaussian factor to the initial yield curve. Conditional bond prices are exponential-affine. Factor and integral transitions are jointly Gaussian.

**[CIR++](cir_plus_plus/README.md)** — A deterministic shift fits the CIR factor to the market curve. It rescales conditional bonds and bond options. The total short rate can be negative even though the stochastic factor stays nonnegative.

**[G2++](g2_plus_plus/README.md)** — A curve shift extends the two-factor Gaussian model. Simulate both factors and the short-rate integral jointly. The European swaption engine uses terminal Monte Carlo.

**[Constant rate](constant_rate/README.md)** — Supplies deterministic discounting for multi-asset pricing.
