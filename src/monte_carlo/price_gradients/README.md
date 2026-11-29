# Common random numbers

To estimate a sensitivity, change the parameter and revalue the same contract. Replay the same random innovations for each path at the bumped values. For a central difference, the path contribution is (payoff at x + h − payoff at x − h)/(2h).

Coupling the two valuations usually reduces the variance of their difference. This is particularly important when the price move is small relative to the payoff noise. A discontinuous payoff can still give many zero contributions and a few large ones. Use the reported gradient standard error to assess the estimate.

The [Philox engine](../../philox/README.md) supplies the draws. The [sensitivity plan](../../price_gradients/README.md) specifies which coordinates move and by how much.

## In this folder

- [node_graph/](node_graph/) — Group sensitivity scenarios that can share a simulation.
- [path_node_graph/](path_node_graph/) — Evaluate sensitivity scenarios for path-dependent contracts.
- [terminal_node_graph/](terminal_node_graph/) — Evaluate sensitivity scenarios for terminal payoffs.
- [coupled_brownian_endpoints.cuh](coupled_brownian_endpoints.cuh) — Nested Brownian endpoints for direct-transition maturity sensitivities.
- [coupled_node_innovations.cuh](coupled_node_innovations.cuh) — Compile-time selection between one shared innovation and node-wise coupling.
- [coupled_poisson_events.cuh](coupled_poisson_events.cuh) — Nested compound-Poisson events shared by jump-model sensitivity adapters.
- [coupled_terminal_simulation.cuh](coupled_terminal_simulation.cuh) — Optional model-owned terminal coupling over the common node kernel.
