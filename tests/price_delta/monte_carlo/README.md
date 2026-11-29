# Monte Carlo spot delta tests

Checks of central-price consistency and spot sensitivities under simulated Markovian and rough paths.

## In this folder

- [central_price_parity_kernel_cuda_test.cu](central_price_parity_kernel_cuda_test.cu) — Check that paired spot bumps preserve the central price under Black–Scholes, Heston and CEV.
- [rough_fft_cuda_test.cpp](rough_fft_cuda_test.cpp) — Check that price and delta agree across FFT batches with the same random draws.
- [rough_n_factor_kernel_cuda_test.cu](rough_n_factor_kernel_cuda_test.cu) — Compare central prices and bumped paths for the rough Heston and quadratic rough Heston lifts.
