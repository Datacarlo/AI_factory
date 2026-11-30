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
- [path_node_graph_launcher.cuh](path_node_graph_launcher.cuh) — Shared host composition and workspace planning for path node graphs.
- [scenario_closed_form_policy.cuh](scenario_closed_form_policy.cuh) — Adapt an existing scalar closed-form policy to a prepared sensitivity scenario.
- [terminal_device_preparation.cuh](terminal_device_preparation.cuh) — Compose model and product adapters into a device-prepared terminal scenario.
- [terminal_device_prepared_launcher.cuh](terminal_device_prepared_launcher.cuh) — Shared host composition for device-prepared terminal Monte Carlo sensitivities.
- [terminal_device_prepared_plan.hpp](terminal_device_prepared_plan.hpp) — Host plan for terminal sensitivities whose row-local nodes are built on GPU.
- [terminal_node_graph_launcher.cuh](terminal_node_graph_launcher.cuh) — Shared host composition and bounded workspace planning for terminal node graphs.
- [terminal_product_sensitivity_policy.cuh](terminal_product_sensitivity_policy.cuh) — Add finite-difference contraction to an existing terminal product policy.
- [terminal_scenario.cuh](terminal_scenario.cuh) — Row-local terminal scenario built from a central model/product pair.
