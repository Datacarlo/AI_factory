# Node graph

These files plan and couple the valuations needed for finite differences. The execution plan and shared-memory sizing determine how the GPU evaluates the nodes.

## In this folder

- [execution_plan.hpp](execution_plan.hpp) — GPU-aware bounded workspace planning shared by Monte Carlo node graphs.
- [capacity.cuh](capacity.cuh) — Compile-time node capacities for selected sensitivity graphs.
- [coupled_interval.cuh](coupled_interval.cuh) — Advance coupled paths over a shared time interval.
- [dynamics_traits.cuh](dynamics_traits.cuh) — Compile-time capabilities shared by terminal sensitivity node evaluators.
- [kernel_shared_memory.cuh](kernel_shared_memory.cuh) — Portable opt-in shared-memory validation for node-graph kernels.
- [mixed_launch_validation.hpp](mixed_launch_validation.hpp) — Engine-neutral validation for selected mixed sensitivity node graphs.
- [mixed_reconstruction_kernel.cuh](mixed_reconstruction_kernel.cuh) — Pathwise reconstruction and moments for selected mixed terminal outputs.
