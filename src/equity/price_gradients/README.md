# Equity price sensitivities

These launchers prepare equity model and contract bumps. They route each valuation to the terminal or path-dependent engine.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Prepare parameter values and apply the requested bump on the GPU.
- [device_prepared_plan.hpp](device_prepared_plan.hpp) — Equity compatibility names for the asset-agnostic compact host plan.
- [device_prepared_stencil_launcher.cuh](device_prepared_stencil_launcher.cuh) — Equity compatibility name for the generic represented-stencil launcher.
- [mixed_path_node_graph_launcher.cuh](mixed_path_node_graph_launcher.cuh) — Public host composition for path sensitivity graphs with mixed outputs.
- [mixed_terminal_node_graph_launcher.cuh](mixed_terminal_node_graph_launcher.cuh) — Public host composition for terminal sensitivity graphs with mixed outputs.
- [path_device_prepared_launcher.cuh](path_device_prepared_launcher.cuh) — Host composition for device-prepared path Monte Carlo sensitivities.
- [path_device_prepared_plan.hpp](path_device_prepared_plan.hpp) — Host plan for non-exercise path sensitivities built row-locally on the GPU.
