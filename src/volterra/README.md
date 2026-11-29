# Rough volatility simulation

In a Volterra model the next state depends on past shocks through a memory kernel. The recipe selects the numerical representation of that memory.

- **Hybrid FFT.** Handle the singular current interval directly. Compute the weighted contribution of past Brownian increments by convolution. Gaussian Volterra models such as rough Bergomi use this approach. [Hybrid scheme](https://arxiv.org/abs/1507.03004)
- **Causal FFT.** When the next shock depends on the current state, update the feedback sequentially and use block convolutions for completed history. Quadratic rough Heston uses this route in correlated multi-asset pricing.
- **Finite-factor lift.** Fit the kernel with a weighted sum of decaying exponentials. Each factor stores one memory contribution. Single-asset rough Heston and quadratic rough Heston use this approximation. The number of factors and the fit affect accuracy.

See the [rough model guide](../model/equity/rough/README.md) for each model’s variance or volatility update.

## In this folder

- [hybrid_fft_pricer_kernel.cuh](hybrid_fft_pricer_kernel.cuh) · [causal_fft_pricer_kernel.cuh](causal_fft_pricer_kernel.cuh) — Pricing engines for Gaussian Volterra paths and causal feedback models.
- [fractional_hybrid_kernel.cuh](fractional_hybrid_kernel.cuh) · [fractional_causal_kernel.cuh](fractional_causal_kernel.cuh) — Construct fractional kernel weights for each discretization.
- [fractional_kernel_approximation.hpp](fractional_kernel_approximation.hpp) · [exponential_kernel.cuh](exponential_kernel.cuh) — Fit a sum of exponentials and evolve its memory factors.
- [hybrid_schedule.cuh](hybrid_schedule.cuh) · [row_workspace.cuh](row_workspace.cuh) — Map observation dates to grid steps and allocate row-specific workspace.
- [price_gradients/](price_gradients/) — Reuse path simulations across sensitivity scenarios.
