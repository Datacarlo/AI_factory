# American option sensitivities

These files prepare the contract inputs used to compute sensitivities for american option.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Prepare parameter values and apply the requested bump on the GPU.
- [device_prepared_frozen_exercise_evaluator.cuh](device_prepared_frozen_exercise_evaluator.cuh) — American payoff reconstruction on row-local sensitivity nodes.
- [device_prepared_frozen_replay_mixed_node_graph_kernel.cuh](device_prepared_frozen_replay_mixed_node_graph_kernel.cuh) — Cooperative frozen replay of selected mixed American graph nodes.
- [device_prepared_frozen_replay_node_graph_kernel.cuh](device_prepared_frozen_replay_node_graph_kernel.cuh) — Cooperative frozen replay of all American sensitivity graph nodes.
- [device_prepared_pricing_policy.cuh](device_prepared_pricing_policy.cuh) — American sensitivities with one central LSM solve and row-local GPU tasks.
- [frozen_replay_mixed_workspace.cuh](frozen_replay_mixed_workspace.cuh) — Persistent workspaces for both mixed American frozen replays.
