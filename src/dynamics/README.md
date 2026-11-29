# Dynamics

These interfaces connect a model state and its time-step rule to the common path simulation loop.

## In this folder

- [adapted_dynamics.cuh](adapted_dynamics.cuh) — Static parameter adapters for reusing one process under another model row.
- [concepts.cuh](concepts.cuh) — Interfaces required by the numerical policies in this directory.
- [path_simulation.cuh](path_simulation.cuh) — Generic path advancement for stochastic dynamics and observation handlers.
