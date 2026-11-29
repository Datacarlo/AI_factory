# CUDA

These utilities check CUDA calls and describe kernel launches. They help identify which operation failed when a GPU reports an error.

## In this folder

- [check_cuda.cuh](check_cuda.cuh) — Check CUDA calls and report failures.
- [cuda_kernel_diagnostics.cpp](cuda_kernel_diagnostics.cpp) · [cuda_kernel_diagnostics.cuh](cuda_kernel_diagnostics.cuh) — Formatting and deduplication for opt-in CUDA kernel diagnostics.
