# Path node graph

These kernels evaluate bumped paths for contracts with intermediate observations. Launchers and workspaces supply the parameters and temporary storage.

## In this folder

- [launcher.cuh](launcher.cuh) — Dispatch the prepared work to the GPU.
- [evaluation_kernel.cuh](evaluation_kernel.cuh) — Price the prepared sensitivity scenarios.
- [mixed_evaluation_kernel.cuh](mixed_evaluation_kernel.cuh) — Multiwarp CRN evaluation of prepared mixed path sensitivity nodes.
- [mixed_launcher.cuh](mixed_launcher.cuh) — Launch scenarios for mixed second derivatives.
- [mixed_preparation_kernel.cuh](mixed_preparation_kernel.cuh) — Prepare one row of mixed path nodes once for every path chunk and shard.
- [mixed_workspace.cuh](mixed_workspace.cuh) — Storage shared by mixed-derivative scenarios.
