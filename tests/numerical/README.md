# Numerical tests

Tests for quantities sensitive to numerical precision, including the Lamperti update, payoff moments and distribution tails.

## In this folder

- [absorbing_lamperti_precision_kernel_cuda_test.cu](absorbing_lamperti_precision_kernel_cuda_test.cu) — Resolve near-beta-one Lamperti increments without FP32 cancellation.
- [constant_payoff_moments_kernel_cuda_test.cu](constant_payoff_moments_kernel_cuda_test.cu) — Production-length raw-moment sums must not reject deterministic FP32 payoffs.
- [noncentral_chi_square_kernel_cuda_test.cu](noncentral_chi_square_kernel_cuda_test.cu) — Compare device Gamma and non-central chi-square tails with SciPy references.
- [numerical_robustness_kernel_cuda_test.cu](numerical_robustness_kernel_cuda_test.cu) — Exercise failure signaling and cancellation-sensitive numerical primitives.
- [philox_kernel_cuda_test.cu](philox_kernel_cuda_test.cu) — Verify the common Philox counter layout and path-local sequence contract.
