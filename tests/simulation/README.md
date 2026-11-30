# Simulation tests

Multi-asset tests check correlated innovations, rough drivers and the short rate used for discounting.

## In this folder

- [correlated_qe_kernel_cuda_test.cu](correlated_qe_kernel_cuda_test.cu) — QE copula, stable Gaussian tails, and independent auxiliary Philox sources.
- [cross_asset_cuda_test.cu](cross_asset_cuda_test.cu) — Exercise correlated equity and rate simulations on the GPU.
- [cross_asset_rates_cuda_test.cu](cross_asset_rates_cuda_test.cu) — Every short-rate family can discount the same equity basket through R.
- [fractional_hybrid_bridge_kernel_cuda_test.cu](fractional_hybrid_bridge_kernel_cuda_test.cu) — Compare the simulated covariance of two rough drivers with the theoretical first-step covariance.
- [mixed_heterogeneous_rough_cuda_test.cu](mixed_heterogeneous_rough_cuda_test.cu) — Check mixed-model baskets containing rough and Markovian assets.
- [mixed_rough_path_parity_kernel_cuda_test.cu](mixed_rough_path_parity_kernel_cuda_test.cu) — Joint rough/Markov payoff versus the same correlated marginal paths.
- [multi_asset_autocall_kernel_cuda_test.cu](multi_asset_autocall_kernel_cuda_test.cu) — Check coupon and redemption amounts on known paths, then exercise the simulation with stochastic rates.
- [multi_asset_cuda_test.cu](multi_asset_cuda_test.cu) — Check joint simulation, pricing and the handling of cross-asset correlations.
- [multi_asset_levy_kernel_cuda_test.cu](multi_asset_levy_kernel_cuda_test.cu) — Gaussian factor coupling for exact NIG and VG one-step transitions.
