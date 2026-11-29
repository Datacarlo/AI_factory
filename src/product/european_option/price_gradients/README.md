# European option sensitivities

These files prepare the contract inputs used to compute sensitivities for european option.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Prepare parameter values and apply the requested bump on the GPU.
- [closed_form_policy.cuh](closed_form_policy.cuh) — Compose existing lognormal analytics with explicit scenario maturity in years.
- [gaussian_node_graph.cuh](gaussian_node_graph.cuh) — European-option binding for the Gaussian-Volterra FFT graph.
- [monte_carlo_policy.cuh](monte_carlo_policy.cuh) — European terminal gradients with an explicit discounted-payoff contraction.
- [node_graph.cuh](node_graph.cuh) — European-option binding for the shared prepared-lift node graph.
