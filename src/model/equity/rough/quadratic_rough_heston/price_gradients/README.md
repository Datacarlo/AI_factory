# Quadratic rough Heston sensitivities

These files prepare Quadratic rough Heston parameter changes for a sensitivity calculation. The pricing engine uses them to evaluate the central and bumped models.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Prepare parameter values and apply the requested bump on the GPU.
- [lift_node_preparation.hpp](lift_node_preparation.hpp) — Prepare and cache the lift coefficients for bumped parameters.
- [path_product_graph.cuh](path_product_graph.cuh) — Connect path-dependent contracts to the shared rough sensitivity engine.
- [terminal_product_graph.cuh](terminal_product_graph.cuh) — Connect terminal contracts to the shared rough sensitivity engine.
