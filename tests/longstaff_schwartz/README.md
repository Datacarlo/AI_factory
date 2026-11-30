# Longstaff–Schwartz tests

Tests of continuation regression, early exercise and the resulting American and Bermudan prices.

## In this folder

- [fixtures/](fixtures/) — Shared input cases for the checks in this directory.
- [basis_and_solver_kernel_cuda_test.cu](basis_and_solver_kernel_cuda_test.cu) — Check small-basis evaluation, FP64 solves, statuses and LSM workspace planning.
- [bates_american_option_cuda_test.cpp](bates_american_option_cuda_test.cpp) — Exercise both compile-time sides of the shared Bates American-option engine.
- [bermudan_swaption_cuda_test.cpp](bermudan_swaption_cuda_test.cpp) — Exercise one- and two-factor Bermudan swaptions through the shared LSM engine.
- [equity_composition_cuda_test.cpp](equity_composition_cuda_test.cpp) — Exercise American LSM composition for Black-Scholes, CEV, Kou, Merton and Schobel-Zhu.
- [heston_american_option_cuda_test.cpp](heston_american_option_cuda_test.cpp) — Exercise both compile-time sides of the shared Heston American-option engine.
- [kou_geometry_cuda_test.cpp](kou_geometry_cuda_test.cpp) — Replay eight Kou regression rows across launch geometries at 2^20 paths.
- [levy_american_option_cuda_test.cpp](levy_american_option_cuda_test.cpp) — Exercise the shared early-exercise engine with both exact Levy schedules.
- [normal_residual_kernel_cuda_test.cu](normal_residual_kernel_cuda_test.cu) — Check the precision and convergence status of the regression residual correction.
- [standard_error_scope_cuda_test.cpp](standard_error_scope_cuda_test.cpp) — Show that the in-sample LSM cashflow SE can be zero while the fit changes by seed.
