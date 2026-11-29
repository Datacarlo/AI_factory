# Product tests

Checks of payoff rules and edge cases, including absorption, maturity changes and barrier monitoring.

## In this folder

- [zero_coupon_bond_up_and_out/](zero_coupon_bond_up_and_out/) — The CUDA test checks the prepared bond coefficients used to monitor an up-and-out call.
- [cliquet_absorption_kernel_cuda_test.cu](cliquet_absorption_kernel_cuda_test.cu) — Payoff regression: absorption, local bounds and shared-path finite differences.
- [geometric_asian_boundary_kernel_cuda_test.cu](geometric_asian_boundary_kernel_cuda_test.cu) — Check geometric Asian absorption and invalid observations through the real policy.
- [geometric_asian_maturity_kernel_cuda_test.cu](geometric_asian_maturity_kernel_cuda_test.cu) — Dense Asian maturity bumps must extend/shorten the whole regular grid.
- [path_product_factorization_cuda_test.cu](path_product_factorization_cuda_test.cu) — Enforce canonical factorization for every public equity product policy.
