# Bermudan swaption sensitivities

These files prepare the contract inputs used to compute sensitivities for bermudan swaption.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Prepare parameter values and apply the requested bump on the GPU.
- [device_prepared_frozen_replay_mixed_node_graph_kernel.cuh](device_prepared_frozen_replay_mixed_node_graph_kernel.cuh) — Cooperative Bermudan frozen replay on graph nodes.
- [device_prepared_frozen_replay_node_graph_kernel.cuh](device_prepared_frozen_replay_node_graph_kernel.cuh) — Cooperative Bermudan frozen replay on graph nodes.
- [device_prepared_pricing_policy.cuh](device_prepared_pricing_policy.cuh) — Bermudan sensitivities from one central LSM policy and row-local GPU tasks.
- [frozen_replay_mixed_workspace.cuh](frozen_replay_mixed_workspace.cuh) — Persistent row preparation for mixed Bermudan frozen replay.
