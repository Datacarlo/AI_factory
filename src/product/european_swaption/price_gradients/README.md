# European swaption sensitivities

These files prepare the contract inputs used to compute sensitivities for european swaption.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Prepare parameter values and apply the requested bump on the GPU.
- [monte_carlo_policy.cuh](monte_carlo_policy.cuh) — European-swaption terminal node policies shared by mono and node-graph MC.
- [terminal_maturity.cuh](terminal_maturity.cuh) — Adapt the common terminal-payment view to a European-swaption row.
