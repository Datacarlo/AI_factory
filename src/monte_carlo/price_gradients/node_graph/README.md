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
- [mixed_row_preparation.cuh](mixed_row_preparation.cuh) — Build row-local axial and corner nodes for selected mixed derivatives.
- [mixed_workspace.cuh](mixed_workspace.cuh) — Engine-neutral workspace for selected mixed sensitivity node graphs.
- [node_indices.cuh](node_indices.cuh) — Compact reconstruction maps from represented stencil nodes to graph nodes.
- [path_group.cuh](path_group.cuh) — Warp-local path group used by cooperative sensitivity-node evaluators.
- [path_team.cuh](path_team.cuh) — Warp- or block-local team assigned to one Monte Carlo path.
- [row_preparation.cuh](row_preparation.cuh) — Build one row's central node, unique sensitivity nodes and reconstruction map.
- [terminal_node_evaluation.cuh](terminal_node_evaluation.cuh) — Cooperative CRN evaluation shared by diagonal and mixed terminal graphs.
- [terminal_node_team_evaluation.cuh](terminal_node_team_evaluation.cuh) — Multiwarp CRN evaluation for large terminal sensitivity graphs.
