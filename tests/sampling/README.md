# Sampling tests

Checks of sample layouts, model simulation, FFT samples and rough-lift preparation.

## In this folder

- [exact_rough_lift_kernel_cuda_test.cu](exact_rough_lift_kernel_cuda_test.cu) — The sample kernels fit each sampled H on the device, using the CPU L2 rule.
- [gaussian_volterra_fft_samples_cuda_test.cpp](gaussian_volterra_fft_samples_cuda_test.cpp) — Symmetric model-only FFT sampling checks for rough Bergomi and rough SABR.
- [host_memory_test.cpp](host_memory_test.cpp) — Check Linux available-RAM parsing without depending on current machine load.
- [model_sampling_contract_cuda_test.cu](model_sampling_contract_cuda_test.cu) — Use Black-Scholes to check shared sampling policies, sources, calendars and execution modes.
- [quadratic_rough_heston_samples_cuda_test.cu](quadratic_rough_heston_samples_cuda_test.cu) — Reproduce a reference quadratic rough Heston path.
- [recipe_replay_cuda_test.cpp](recipe_replay_cuda_test.cpp) — Verify generated FFT recipe metadata and real replay for both sample layouts.
- [rough_heston_samples_cuda_test.cu](rough_heston_samples_cuda_test.cu) — CUDA sampling checks for the prepared rough-Heston Markovian lift.
- [volterra_fft_scan_parity_cuda_test.cu](volterra_fft_scan_parity_cuda_test.cu) — The FFT and path scan may be fused or separated without changing samples.
