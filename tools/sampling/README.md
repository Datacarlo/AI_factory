# Sample generation

These tools draw model parameters within recipe bounds and request simulated observations from the [sampling kernels](../../src/sample/README.md). Use the [sample catalogue](../../catalog/samples/) to choose a model and its generator.

## In this folder

- [generated/](generated/) — Model-specific bindings produced by the code generator.
- [parameters/](parameters/) — Generate rows of model, curve or contract inputs.
- [host_memory.hpp](host_memory.hpp) — Host RAM available to a sample plan, including Linux reclaimable page cache.
- [host_philox.hpp](host_philox.hpp) — Host-side Philox-4x32-10 used to materialize reproducible model rows.
- [model_sample_generation.cuh](model_sample_generation.cuh) — Generic host orchestration for model-only CUDA sample recipes.
