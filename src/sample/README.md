# Simulated samples

A sample row gives model parameters, observation times and simulated values. The model draws its parameters from the bounds in the recipe. In the public IID collection, each simulation gets a fresh parameter draw.

For equity, a sample can provide the terminal spot used to train a conditional generator. Standalone short-rate models can supply rates or factors. The recipe identifies the output coordinates. Curve-fitted rate models are offered through pricing datasets.

The [sampling kernels](sample_kernels.cuh) also support several paths per parameter. The [Volterra kernels](volterra_fft_sample_kernels.cuh) build rough histories where needed. See the [sample catalogue](../../catalog/samples/).

## In this folder

- [sample_kernels.cuh](sample_kernels.cuh) — Generic persistent CUDA kernels for model-only state sampling.
- [volterra_fft_sample_kernels.cuh](volterra_fft_sample_kernels.cuh) — Block-cooperative cuFFTDx sampling for Gaussian-Volterra model paths.
- [concepts.cuh](concepts.cuh) — Interfaces required by the numerical policies in this directory.
- [model_bindings.cuh](model_bindings.cuh) — Connect model-specific sampling entry points to the shared sampler.
- [observations.cuh](observations.cuh) — Reusable model-state projections and coalesced sample output writers.
- [parameter_bounds.cuh](parameter_bounds.cuh) — Small host/device configuration for autonomous sample parameter laws.
- [sources.cuh](sources.cuh) — Parameter and calendar sources independent from CUDA execution strategy.
- [types.cuh](types.cuh) — Small value types shared by parameter and schedule sampling policies.
- [validation.cuh](validation.cuh) — Host validation helpers shared by sampling sources and specialized engines.
