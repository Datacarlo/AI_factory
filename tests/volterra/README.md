# Volterra tests

Checks of convolution schedules and GPU volatility and pricing kernels for rough models.

## In this folder

- [causal_fft_pricing_kernel_cuda_test.cu](causal_fft_pricing_kernel_cuda_test.cu) — Causal FFT versus the same model cells evaluated by direct convolution.
- [causal_fft_volatility_kernel_cuda_test.cu](causal_fft_volatility_kernel_cuda_test.cu) — Causal volatility-only FFT versus direct convolution with identical factors.
- [hybrid_schedule_kernel_cuda_test.cu](hybrid_schedule_kernel_cuda_test.cu) — Verify every rounded Volterra observation reaches its handler and final payoff.
- [rough_volterra_product_policy_cuda_test.cu](rough_volterra_product_policy_cuda_test.cu) — Prove that dense path products plug into the shared rough FFT engine.
- [volterra_fft_workspace_bounds_kernel_cuda_test.cu](volterra_fft_workspace_bounds_kernel_cuda_test.cu) — Verify overflow-safe Volterra FFT workspace arithmetic before any CUDA allocation.
- [volterra_kernel_policy_cuda_test.cu](volterra_kernel_policy_cuda_test.cu) — Host/device-compilation and stress checks for reusable Volterra kernels.
