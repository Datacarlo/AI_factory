# Log-modulated rough Bergomi sensitivities

The central price and its finite differences share the same Gaussian draws.
A change in the rate or dividend yield shifts the log spot at observation time
$t$ by $(\Delta r-\Delta q)t$. Applying the shift at each observation avoids
accumulating small rounding errors over the time grid. Each scenario discounts
its own cash flows.

## Estimators

- **European, digital, asset-or-nothing, gap and straddle options.** Conditional on
  the variance driver, the terminal spot is lognormal. We integrate out the
  independent Brownian component. Its conditional log variance is
  $(1-\rho^2)\sum_i V_i\Delta t$.
- **Arithmetic and geometric Asian calls, forward starts, lookbacks and up-and-in
  calls.** Half the paths use the original law. The other half shift the independent
  Gaussian draws towards larger spots. Each scenario weights its payoff by
  $2/(1+\exp(L))$, where $L$ is the log density ratio of the shifted law to
  the original law. The same mixture choice applies to every bump.
- **Other contracts.** Evaluate the payoff directly on each simulated path.

All three estimators use the same time grid and volatility kernel. The standard
errors measure sampling variation after conditioning or weighting.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Apply model bumps on the GPU.
- [gradient_path.cuh](gradient_path.cuh) — Apply rate and dividend shifts at the observation dates.
- [conditional_terminal.cuh](conditional_terminal.cuh) — Price terminal payoffs given the variance driver.
- [defensive_sampling.cuh](defensive_sampling.cuh) — Shift and reweight trajectories before differencing.
- [path_product_graph.cuh](path_product_graph.cuh) — Connect monitored contracts to the shared rough sensitivity engine.
- [terminal_product_graph.cuh](terminal_product_graph.cuh) — Connect terminal contracts to the shared engine.
