# Sensitivities of analytical prices

These kernels evaluate analytical prices at the points of a sensitivity stencil. Cooperative variants share work across GPU threads.

## In this folder

- [device_prepared_cooperative_kernel.cuh](device_prepared_cooperative_kernel.cuh) — One cooperative block prepares and evaluates one compact sensitivity row.
- [device_prepared_cooperative_mixed_kernel.cuh](device_prepared_cooperative_mixed_kernel.cuh) — One cooperative block evaluates one selected closed-form Hessian graph.
- [device_prepared_kernel.cuh](device_prepared_kernel.cuh) — One thread prepares and evaluates one analytical price with selected sensitivities.
- [device_prepared_mixed_kernel.cuh](device_prepared_mixed_kernel.cuh) — One thread prepares and evaluates one selected closed-form Hessian graph.
- [mixed_workspace.cuh](mixed_workspace.cuh) — Storage shared by mixed-derivative scenarios.
