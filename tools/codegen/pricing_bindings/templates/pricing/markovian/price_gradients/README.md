# Pricing · Markovian · price sensitivities templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [device_prepared_monte_carlo_path_product.cu.tpl](device_prepared_monte_carlo_path_product.cu.tpl) — Evaluate path-dependent sensitivities with GPU-prepared inputs.
- [device_prepared_monte_carlo_terminal_product.cu.tpl](device_prepared_monte_carlo_terminal_product.cu.tpl) — Evaluate terminal sensitivities with GPU-prepared inputs.
- [device_prepared_path_node_graph_declarations.cuh.tpl](device_prepared_path_node_graph_declarations.cuh.tpl) — Declare path-dependent sensitivities with GPU-prepared inputs.
- [device_prepared_path_product.cuh.tpl](device_prepared_path_product.cuh.tpl) — Declare path-dependent sensitivities with GPU-prepared inputs.
- [device_prepared_terminal_node_graph_declarations.cuh.tpl](device_prepared_terminal_node_graph_declarations.cuh.tpl) — Declare terminal sensitivities with GPU-prepared inputs.
- [device_prepared_terminal_product.cuh.tpl](device_prepared_terminal_product.cuh.tpl) — Declare terminal sensitivities with GPU-prepared inputs.
