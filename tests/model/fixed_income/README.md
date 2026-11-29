# Model · Fixed income tests

Checks of short-rate transitions, analytical bond prices and rate derivatives.

## In this folder

- [fixtures/](fixtures/) — Shared input cases for the checks in this directory.
- [cir_kernel_cuda_test.cu](cir_kernel_cuda_test.cu) — Validate exact CIR transitions and affine fixed-income identities.
- [cir_plus_plus_kernel_cuda_test.cu](cir_plus_plus_kernel_cuda_test.cu) — CIR++ curve fitting, conditional analytics and LSM integration.
- [cir_rate_options_cuda_test.cu](cir_rate_options_cuda_test.cu) — Compare CIR rate-option launchers with independent QuantLib 1.43 values.
- [fixed_income_analytics_contract_kernel_cuda_test.cu](fixed_income_analytics_contract_kernel_cuda_test.cu) — Compile-time coverage of the canonical fixed-income analytics surface.
- [fixed_income_dynamics_policy_kernel_cuda_test.cu](fixed_income_dynamics_policy_kernel_cuda_test.cu) — Validate the market-neutral dynamics contracts on fixed-income models.
- [flat_curve_kernel_cuda_test.cu](flat_curve_kernel_cuda_test.cu) — Validate the flat term structure and its exact Nelson-Siegel embedding on CUDA.
