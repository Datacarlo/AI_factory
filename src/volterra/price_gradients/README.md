# Rough-model price sensitivities

These files couple rough paths across bumps. The Gaussian FFT and prepared-lift kernels use the corresponding representation of volatility history.

For rough Bergomi, rough Stein–Stein and log-modulated rough Bergomi, the first-order FFT engine can simulate one path for the central price and both sides of the rate and dividend bumps. At each observation it multiplies the spot by $\exp((\Delta r-\Delta q)t)$. Each scenario keeps its own discount factors, coupon history and stopping date.

Sharing requires the same time grid, volatility kernel and stochastic dynamics. Rough SABR evolves a separate spot for each carry scenario.

For rough Heston and quadratic rough Heston, the lift updates the volatility
factors once per step for the central path and the four rate and yield bumps.
Each scenario keeps its own log spot, drift and cash flows. A separate kernel
handles the other sensitivities before the common reduction.

## In this folder

- [gaussian_carry_path.cuh](gaussian_carry_path.cuh) — Apply rate and dividend shifts at observation times for multiplicative log-spot dynamics.
- [gaussian_fft_node_graph_kernel.cuh](gaussian_fft_node_graph_kernel.cuh) — Group compatible scenarios for terminal and path-dependent products.
- [gaussian_path_node_evaluation.cuh](gaussian_path_node_evaluation.cuh) — Path-product evaluation on a cached Gaussian-Volterra convolution.
- [gaussian_path_product_graph.cuh](gaussian_path_product_graph.cuh) — Product-generic path sensitivity graph for Gaussian Volterra models.
- [gaussian_terminal_product_graph.cuh](gaussian_terminal_product_graph.cuh) — Generic terminal-product binding for the Gaussian-Volterra FFT graph.
- [legacy_spot_delta_graph.cuh](legacy_spot_delta_graph.cuh) — Compatibility launchers for the historical rough price/spot-delta API.
- [path_node_evaluation.cuh](path_node_evaluation.cuh) — Shared path-product evaluation for rough sensitivity nodes.
- [prepared_lift_node_cache.hpp](prepared_lift_node_cache.hpp) — Host cache for model-node dynamics of a fixed-factor Volterra lift.
- [prepared_lift_node_graph_kernel.cuh](prepared_lift_node_graph_kernel.cuh) — Bounded CRN node graph for host-prepared fixed-factor Volterra lifts.
- [prepared_lift_path_product_graph.cuh](prepared_lift_path_product_graph.cuh) — Path-product binding for the shared rough lift sensitivity graph.
- [prepared_lift_row_graph.hpp](prepared_lift_row_graph.hpp) — Reuse common sensitivity stencils while mapping lift nodes to cached dynamics.
- [terminal_node_policy.cuh](terminal_node_policy.cuh) — Product payoff policy shared by terminal rough lift and Gaussian FFT graphs.
- [terminal_product_graph.cuh](terminal_product_graph.cuh) — Generic terminal-product binding for the host-prepared rough lift graph.
