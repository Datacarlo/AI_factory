# Model · Equity tests

Model-specific CUDA tests check equity dynamics and payoffs. The rough subfolder covers models with volatility memory.

## In this folder

- [rough/](rough/) — Simulate models with Volterra memory.
- [bates_dynamics_kernel_cuda_test.cu](bates_dynamics_kernel_cuda_test.cu) — Verify Bates preparation and the explicit one-step jump composition.
- [bates_path_products_cuda_test.cpp](bates_path_products_cuda_test.cpp) — Compare the three uniform one-block Bates product launchers on CUDA.
- [bates_terminal_payoffs_cuda_test.cpp](bates_terminal_payoffs_cuda_test.cpp) — Exercise Bates terminal-payoff launchers and payoff identities.
- [black_scholes_kernel_cuda_test.cu](black_scholes_kernel_cuda_test.cu) — Verify exact Black-Scholes dynamics and closed-form product identities.
- [equity_dynamics_policy_kernel_cuda_test.cu](equity_dynamics_policy_kernel_cuda_test.cu) — Validate the market-neutral dynamics contracts on every non-rough equity model.
- [heston_path_products_cuda_test.cpp](heston_path_products_cuda_test.cpp) — Compare the three uniform one-block Heston product launchers on CUDA.
- [heston_terminal_payoffs_cuda_test.cpp](heston_terminal_payoffs_cuda_test.cpp) — Exercise Heston terminal-payoff launchers and exact pathwise identities.
- [jump_and_diffusion_dynamics_kernel_cuda_test.cu](jump_and_diffusion_dynamics_kernel_cuda_test.cu) — Verify preparation, transition and Philox replay for Merton, Kou, CEV and Schobel-Zhu.
- [levy_dynamics_kernel_cuda_test.cu](levy_dynamics_kernel_cuda_test.cu) — Verify the common samplers and exact VG/NIG dynamics contracts.
- [sabr_absorbing_boundary_cuda_test.cpp](sabr_absorbing_boundary_cuda_test.cpp) — Compare beta=0 SABR with the killed arithmetic-Brownian reference law.
