# CUDA tests

Checks of CUDA diagnostics, pricing launches and simulation schedules.

## In this folder

- [cuda_kernel_diagnostics_test.cu](cuda_kernel_diagnostics_test.cu) — Runtime checks for CUDA kernel resource and occupancy inspection.
- [cuda_pricing_runner_test_kernel.cu](cuda_pricing_runner_test_kernel.cu) — Exercise the offline CUDA runner independently of a catalog recipe.
- [pricing_launch_plan_test.cpp](pricing_launch_plan_test.cpp) — Host-only geometry, overflow and native-workspace ownership regression tests.
- [simulation_schedule_validation_test.cpp](simulation_schedule_validation_test.cpp) — Host-side boundary tests for calendar and fixed-step launch validation.
