# Variance gamma sensitivities

These files prepare Variance gamma parameter changes for a sensitivity calculation. The pricing engine uses them to evaluate the central and bumped models.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Prepare parameter values and apply the requested bump on the GPU.
- [coupled_dynamics.cuh](coupled_dynamics.cuh) · [coupled_dynamics_impl.cuh](coupled_dynamics_impl.cuh) — Advance bumped states using shared random draws.
