# Markovian equity models

The current state determines the next transition. Exact increments can span a whole interval when the contract only observes its endpoint. Path-dependent contracts still need each observation.

## In this folder

**[Black–Scholes](black_scholes/README.md)** — Constant volatility gives an exact lognormal spot transition. A European vanilla option also has an analytical price.

**[CEV](cev/README.md)** — Volatility depends on spot through an elasticity exponent. The Milstein step retains the local-volatility correction and absorbs the spot at zero.

**[Heston](heston/README.md)** — Square-root variance drives the spot. The quadratic-exponential scheme matches conditional variance moments and includes a martingale correction for the stock (QE-M).

**[Heston 3/2](heston_3_2/README.md)** — The reciprocal of variance follows a square-root process. A Milstein step updates that reciprocal and floors it above zero. Log spot uses variance at the start of the step.

**[SABR](sabr/README.md)** — The volatility coefficient has an exact lognormal update. The spot uses an absorbing Lamperti step, with a log-spot branch near unit elasticity. Initial relative volatility sets the dimensional coefficient through the initial spot.

**[Schöbel–Zhu](schobel_zhu/README.md)** — Signed volatility reverts to a long-run level. Simulate its Gaussian endpoint and update log spot with the starting volatility and a correlated shock.

**[Bates](bates/README.md)** — Heston QE-M supplies the diffusion. A Poisson count determines the number of lognormal jumps. Conditional on that count, their total log size is Gaussian. The drift compensates the jumps.

**[Merton](merton/README.md)** — Log spot combines an exact Gaussian diffusion and a Poisson number of normal log jumps. Subtract the expected relative jump per unit time from the drift.

**[Kou](kou/README.md)** — Positive and negative log jumps have exponential tails. Conditional jump counts and sums give the interval increment, including its risk-neutral drift correction.

**[Variance Gamma](variance_gamma/README.md)** — Draw a gamma business-time increment, then a normal return conditional on that clock. The exponential moment of the increment supplies the martingale correction.

**[Normal inverse Gaussian](normal_inverse_gaussian/README.md)** — An inverse-Gaussian clock sets the mean and variance of a conditional normal return. The exponential moment fixes the drift of the stock.

The [historical Stein–Stein implementation](stein_stein/README.md) uses a zero long-run volatility level.
