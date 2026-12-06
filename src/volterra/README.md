# Rough volatility simulation

In a Volterra model the next state depends on past shocks through a memory kernel. The recipe selects the numerical representation of that memory.

- **Hybrid FFT.** Handle the singular current interval directly. Compute the weighted contribution of past Brownian increments by convolution. Gaussian Volterra models such as rough Bergomi use this approach. [Hybrid scheme](https://arxiv.org/abs/1507.03004)
- **Causal FFT.** When the next shock depends on the current state, update the feedback sequentially and use block convolutions for completed history. Quadratic rough Heston uses this route in correlated multi-asset pricing.
- **Finite-factor lift.** Fit the kernel with a weighted sum of decaying exponentials. Each factor stores one memory contribution. Single-asset rough Heston and quadratic rough Heston use this approximation. The number of factors and the fit affect accuracy. [Abi Jaber and El Euch, multi-factor approximation](https://arxiv.org/abs/1801.10359) · [Bayer and Breneis, weak simulation for rough Heston](https://arxiv.org/abs/2310.04146)

See the [rough model guide](../model/equity/rough/README.md) for each model’s variance or volatility update.

## In this folder

- [hybrid_fft_pricer_kernel.cuh](hybrid_fft_pricer_kernel.cuh) · [causal_fft_pricer_kernel.cuh](causal_fft_pricer_kernel.cuh) — Pricing engines for Gaussian Volterra paths and causal feedback models.
- [fractional_hybrid_kernel.cuh](fractional_hybrid_kernel.cuh) · [fractional_causal_kernel.cuh](fractional_causal_kernel.cuh) — Construct fractional kernel weights for each discretization.
- [fractional_kernel_approximation.hpp](fractional_kernel_approximation.hpp) · [exponential_kernel.cuh](exponential_kernel.cuh) — Fit a sum of exponentials and evolve its memory factors.
- [hybrid_schedule.cuh](hybrid_schedule.cuh) · [row_workspace.cuh](row_workspace.cuh) — Map observation dates to grid steps and allocate row-specific workspace.
- [price_gradients/](price_gradients/) — Reuse path simulations across sensitivity scenarios.
- [block_fft_convolution.cuh](block_fft_convolution.cuh) — Block-cooperative padded linear convolution built on a caller-selected FFT.
- [causal_fft_core_kernel.cuh](causal_fft_core_kernel.cuh) — Update the causal Volterra history and convolve completed blocks by FFT.
- [causal_fft_volatility_kernel.cuh](causal_fft_volatility_kernel.cuh) — Product-independent causal FFT generation of a rough volatility path.
- [concepts.cuh](concepts.cuh) — Compile-time contracts for Gaussian-Volterra hybrid path simulation.
- [fractional_kernel.cuh](fractional_kernel.cuh) — Fractional power-kernel coefficients shared by Volterra schemes.
- [fractional_relaxation.cuh](fractional_relaxation.cuh) — Deterministic fractional mean relaxation, evaluated during grid preparation.
- [fractional_resolvent_hybrid_kernel.cuh](fractional_resolvent_hybrid_kernel.cuh) — Hybrid discretization of a mean-reverting fractional Gaussian resolvent.
- [hybrid_fft.cuh](hybrid_fft.cuh) — cuFFTDx types and deterministic Gaussian access shared by Volterra engines.
- [hybrid_fft_price_delta_workspace.cuh](hybrid_fft_price_delta_workspace.cuh) — Paired FFT pricing adds only delta partial moments to the original workspace.
- [hybrid_fft_tuning.cuh](hybrid_fft_tuning.cuh) — Central compile-time geometry profile for Volterra FFT pricing and sampling.
- [hybrid_fft_volatility_kernel.cuh](hybrid_fft_volatility_kernel.cuh) — Product-independent Gaussian-Volterra FFT driven by correlated Brownian cells.
- [hybrid_fft_workspace.cuh](hybrid_fft_workspace.cuh) — Caller-owned workspace contract for chunked Gaussian-Volterra FFT pricing.
- [hybrid_path_simulation.cuh](hybrid_path_simulation.cuh) — Advance a Volterra path using the supplied observations and convolution workspace.
- [log_modulated_hybrid_kernel.cuh](log_modulated_hybrid_kernel.cuh) — Hybrid discretization for the normalized log-modulated fractional kernel.
- [path_time_coefficient.cuh](path_time_coefficient.cuh) — Kernel-dependent time data cached once per grid, never computed per path.
- [pricing_row.cuh](pricing_row.cuh) — Model, product and calendar data shared by Volterra pricing engines.
