# Terminal node graph

These kernels price terminal payoffs at the requested bumps. Reconstruction combines the resulting values into sensitivities.

## In this folder

- [launcher.cuh](launcher.cuh) — Dispatch the prepared work to the GPU.
- [evaluation_kernel.cuh](evaluation_kernel.cuh) — Price the prepared sensitivity scenarios.
- [mixed_evaluation_kernel.cuh](mixed_evaluation_kernel.cuh) — Device preparation and cooperative evaluation of mixed terminal graph nodes.
- [mixed_launcher.cuh](mixed_launcher.cuh) — Launch scenarios for mixed second derivatives.
- [reconstruction_kernel.cuh](reconstruction_kernel.cuh) — Combine scenario values into requested derivatives.
- [workspace.cuh](workspace.cuh) — Device storage shared by the pricing stages.
