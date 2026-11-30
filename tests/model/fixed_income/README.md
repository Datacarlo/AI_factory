# Model · Fixed income tests

Checks of short-rate transitions, analytical bond prices and rate derivatives.

## In this folder

### Shared checks and fixtures

- [fixtures/](fixtures/) — Shared input cases for the checks in this directory.
- [fixed_income_analytics_contract_kernel_cuda_test.cu](fixed_income_analytics_contract_kernel_cuda_test.cu) — Compile-time coverage of the canonical fixed-income analytics surface.
- [fixed_income_dynamics_policy_kernel_cuda_test.cu](fixed_income_dynamics_policy_kernel_cuda_test.cu) — Validate the market-neutral dynamics contracts on fixed-income models.
- [flat_curve_kernel_cuda_test.cu](flat_curve_kernel_cuda_test.cu) — Validate the flat term structure and its exact Nelson-Siegel embedding on CUDA.
- [one_factor_european_swaptions_kernel_cuda_test.cu](one_factor_european_swaptions_kernel_cuda_test.cu) — Validate every one-factor Jamshidian launcher against independent FP64 data.

### CIR and CIR++

- [cir_kernel_cuda_test.cu](cir_kernel_cuda_test.cu) — Validate exact CIR transitions and affine fixed-income identities.
- [cir_plus_plus_kernel_cuda_test.cu](cir_plus_plus_kernel_cuda_test.cu) — CIR++ curve fitting, conditional analytics and LSM integration.
- [cir_rate_options_cuda_test.cu](cir_rate_options_cuda_test.cu) — Compare CIR rate-option launchers with independent QuantLib 1.43 values.

### G2 and G2++

- [g2_caplet_cuda_test.cu](g2_caplet_cuda_test.cu) — Compare the G2 caplet CUDA launcher with an FP64 formula.
- [g2_covariance_kernel_cuda_test.cu](g2_covariance_kernel_cuda_test.cu) — Compare mixed-speed G2/G2++ moments with independent host kernel integration.
- [g2_european_swaption_cuda_test.cpp](g2_european_swaption_cuda_test.cpp) — Qualify shared terminal MC for G2 and both fitted curves on catalogue core/stress rows.
- [g2_kernel_cuda_test.cu](g2_kernel_cuda_test.cu) — Validate exact G2 transitions and standalone affine analytics on CUDA.
- [g2_plus_plus_caplet_cuda_test.cpp](g2_plus_plus_caplet_cuda_test.cpp) — Compare the G2++ caplet CUDA launcher with one FP64 CPU formula.
- [g2_plus_plus_kernel_cuda_test.cu](g2_plus_plus_kernel_cuda_test.cu) — Validate G2++ curve fitting and affine analytics on CUDA.
- [g2_plus_plus_rate_options_cuda_test.cu](g2_plus_plus_rate_options_cuda_test.cu) — Compare G2++ rate-option launchers with independent FP64 formulas.
- [g2_plus_plus_svensson_caplet_cuda_test.cpp](g2_plus_plus_svensson_caplet_cuda_test.cpp) — Compare Svensson-fitted G2++ caplets with an FP64 CPU formula.
- [g2_rate_options_cuda_test.cu](g2_rate_options_cuda_test.cu) — Compare three G2 rate-option launchers with independent FP64 formulas.

### Hull–White

- [hull_white_caplet_cuda_test.cpp](hull_white_caplet_cuda_test.cpp) — Compare the Hull-White caplet CUDA launcher with one FP64 CPU formula.
- [hull_white_kernel_cuda_test.cu](hull_white_kernel_cuda_test.cu) — Validate Nelson-Siegel and exact Hull-White building blocks on CUDA.
- [hull_white_rate_options_cuda_test.cu](hull_white_rate_options_cuda_test.cu) — Compare Hull-White rate-option launchers with independent FP64 formulas.
- [hull_white_svensson_caplet_cuda_test.cpp](hull_white_svensson_caplet_cuda_test.cpp) — Compare Svensson-fitted Hull-White caplets with an FP64 CPU formula.

### Ornstein–Uhlenbeck and Vasicek

- [ornstein_uhlenbeck_bond_barrier_cuda_test.cpp](ornstein_uhlenbeck_bond_barrier_cuda_test.cpp) — Contract checks for the OU grid-monitored zero-coupon bond barrier call.
- [ornstein_uhlenbeck_caplet_cuda_test.cu](ornstein_uhlenbeck_caplet_cuda_test.cu) — Compare the Ornstein-Uhlenbeck caplet CUDA launcher with an FP64 formula.
- [ornstein_uhlenbeck_european_swaptions_cuda_test.cu](ornstein_uhlenbeck_european_swaptions_cuda_test.cu) — Compare OU Jamshidian swaption launchers with independent FP64 formulas.
- [ornstein_uhlenbeck_kernel_cuda_test.cu](ornstein_uhlenbeck_kernel_cuda_test.cu) — Validate exact OU transitions and closed-form fixed-income identities.
- [ornstein_uhlenbeck_rate_options_cuda_test.cu](ornstein_uhlenbeck_rate_options_cuda_test.cu) — Compare three OU rate-option launchers with independent FP64 formulas.
- [vasicek_caplet_cuda_test.cu](vasicek_caplet_cuda_test.cu) — Compare the Vasicek caplet CUDA launcher with an FP64 formula.
- [vasicek_kernel_cuda_test.cu](vasicek_kernel_cuda_test.cu) — Validate exact Vasicek transitions and closed-form fixed-income identities.
- [vasicek_rate_options_cuda_test.cu](vasicek_rate_options_cuda_test.cu) — Compare three Vasicek rate-option launchers with independent FP64 formulas.
