# Frozen replay node graph

The launchers replay bumped early-exercise valuations. Reconstruction kernels combine the node values into the requested sensitivities.

## In this folder

- [launcher.cuh](launcher.cuh) — Dispatch the prepared work to the GPU.
- [mixed_launcher.cuh](mixed_launcher.cuh) — Launch scenarios for mixed second derivatives.
- [mixed_preparation.cuh](mixed_preparation.cuh) — Shared row-local stencil preparation for mixed frozen replay.
- [mixed_reconstruction_kernel.cuh](mixed_reconstruction_kernel.cuh) — Reconstruct selected frozen-replay derivatives from mixed graph-node values.
- [reconstruction_kernel.cuh](reconstruction_kernel.cuh) — Combine scenario values into requested derivatives.
- [value_policy.cuh](value_policy.cuh) — Scalar node values produced by frozen replay.
