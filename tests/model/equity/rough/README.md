# Model · Equity · Rough tests

Checks of Gaussian Volterra paths, quadratic rough Heston and rough-model payoff calculations.

## In this folder

- [gaussian_volterra_dynamics_kernel_cuda_test.cu](gaussian_volterra_dynamics_kernel_cuda_test.cu) — Check the shared fractional kernel and the two Gaussian-Volterra path maps.
- [gaussian_volterra_european_option_cuda_test.cpp](gaussian_volterra_european_option_cuda_test.cpp) — Exercise the unique fused-FFT pricing path for rough Bergomi and rough SABR.
- [quadratic_rough_heston_asian_options_cuda_test.cu](quadratic_rough_heston_asian_options_cuda_test.cu) — Exercise arithmetic and geometric Asian products on the QRH N-factor engine.
- [quadratic_rough_heston_european_option_cuda_test.cu](quadratic_rough_heston_european_option_cuda_test.cu) — Qualify quadratic rough-Heston factor, time-step and H-grid convergence.
- [quadratic_rough_heston_preparation_cuda_test.cu](quadratic_rough_heston_preparation_cuda_test.cu) — Exercise host validation and finite-coefficient guarantees for quadratic rough-Heston lifts.
- [rough_heston_european_option_cuda_test.cu](rough_heston_european_option_cuda_test.cu) — Validate fixed-factor preparation and rough-Heston European pricing.
