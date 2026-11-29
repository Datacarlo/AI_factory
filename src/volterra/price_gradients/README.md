# Rough-model price sensitivities

These files couple rough paths across bumps. The Gaussian FFT and prepared-lift kernels use the corresponding representation of volatility history.

## In this folder

- [gaussian_fft_node_graph_kernel.cuh](gaussian_fft_node_graph_kernel.cuh) — Terminal sensitivity graph for Gaussian Volterra paths using shared FFTs.
- [gaussian_path_node_evaluation.cuh](gaussian_path_node_evaluation.cuh) — Path-product evaluation on a cached Gaussian-Volterra convolution.
- [gaussian_path_product_graph.cuh](gaussian_path_product_graph.cuh) — Product-generic path sensitivity graph for Gaussian Volterra models.
- [gaussian_terminal_product_graph.cuh](gaussian_terminal_product_graph.cuh) — Generic terminal-product binding for the Gaussian-Volterra FFT graph.
- [legacy_spot_delta_graph.cuh](legacy_spot_delta_graph.cuh) — Compatibility launchers for the historical rough price/spot-delta API.
- [path_node_evaluation.cuh](path_node_evaluation.cuh) — Shared path-product evaluation for rough sensitivity nodes.
- [prepared_lift_node_cache.hpp](prepared_lift_node_cache.hpp) — Host cache for model-node dynamics of a fixed-factor Volterra lift.
