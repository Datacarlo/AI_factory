# Common random numbers

To estimate a sensitivity, change the parameter and revalue the same contract. Replay the same random innovations for each path at the bumped values. For a central difference, the path contribution is (payoff at x + h − payoff at x − h)/(2h).

Coupling the two valuations usually reduces the variance of their difference. This is particularly important when the price move is small relative to the payoff noise. A discontinuous payoff can still give many zero contributions and a few large ones. Use the reported gradient standard error to assess the estimate.

The [Philox engine](../../philox/README.md) supplies the draws. The [sensitivity plan](../../price_gradients/README.md) specifies which coordinates move and by how much.

[Milstein and Tretyakov](https://doi.org/10.20347/WIAS.PREPRINT.808) analyse the error of finite differences with shared random draws.

## In this folder

- [node_graph/](node_graph/) — Group sensitivity scenarios that can share a simulation.
- [path_node_graph/](path_node_graph/) — Evaluate sensitivity scenarios for path-dependent contracts.
- [terminal_node_graph/](terminal_node_graph/) — Evaluate sensitivity scenarios for terminal payoffs.
- [carry_pair.hpp](carry_pair.hpp) — Locate the rate and dividend sensitivities in the requested output order.
- [coupled_brownian_endpoints.cuh](coupled_brownian_endpoints.cuh) — Nested Brownian endpoints for direct-transition maturity sensitivities.
- [coupled_node_innovations.cuh](coupled_node_innovations.cuh) — Compile-time selection between one shared innovation and node-wise coupling.
- [coupled_poisson_events.cuh](coupled_poisson_events.cuh) — Nested compound-Poisson events shared by jump-model sensitivity adapters.
- [coupled_terminal_simulation.cuh](coupled_terminal_simulation.cuh) — Optional model-owned terminal coupling over the common node kernel.
- [device_prepared_diagonal_kernel.cuh](device_prepared_diagonal_kernel.cuh) — Generic one-block-per-(row,sensitivity) diagonal Monte Carlo kernel.
- [device_prepared_first_sensitivity_kernel.cuh](device_prepared_first_sensitivity_kernel.cuh) — Estimate each first derivative on one block per row. Eligible rate and dividend bumps share a block and a path.
- [device_prepared_path_node_graph.cuh](device_prepared_path_node_graph.cuh) — Public composition point for path-dependent sensitivity node graphs.
- [device_prepared_stencil_kernel.cuh](device_prepared_stencil_kernel.cuh) — Materialize represented stencils from compact row and sensitivity inputs.
- [device_prepared_terminal_diagonal_kernel.cuh](device_prepared_terminal_diagonal_kernel.cuh) — Terminal composition over the generic diagonal Monte Carlo kernel.
- [device_prepared_terminal_kernel.cuh](device_prepared_terminal_kernel.cuh) — One block per (row, sensitivity), with finite-difference nodes built on device.
- [device_prepared_terminal_node_graph.cuh](device_prepared_terminal_node_graph.cuh) — Public composition point for the terminal sensitivity node graph.
- [device_prepared_terminal_price_kernel.cuh](device_prepared_terminal_price_kernel.cuh) — Compute central prices for terminal and monitored payoffs using rows prepared on the GPU.
- [path_schedule.cuh](path_schedule.cuh) — Compact schedule metadata shared by mono and node-graph path sensitivities.
- [path_sensitivity_policy.cuh](path_sensitivity_policy.cuh) — Shared node preparation and coupled payoff evolution for path sensitivities.
- [terminal_sensitivity_policy.cuh](terminal_sensitivity_policy.cuh) — Shared terminal-node preparation and payoff contraction for MC sensitivities.
- [tuning.cuh](tuning.cuh) — Replaceable compile-time tuning for terminal Monte Carlo sensitivities.
