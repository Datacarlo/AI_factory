# Interest rate sensitivities

These policies prepare rate-model, curve and contract perturbations. The bond-barrier files handle monitoring while the closed-form policy evaluates analytical prices.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Prepare parameter values and apply the requested bump on the GPU.
- [bond_barrier_first_policy.cuh](bond_barrier_first_policy.cuh) — First-order CRN sensitivities of a grid-monitored zero-coupon bond barrier.
- [bond_barrier_launch.cuh](bond_barrier_launch.cuh) — Bond observation tables shared by all paths in each first-sensitivity block.
- [closed_form_policy.cuh](closed_form_policy.cuh) — Adapt an existing fixed-income closed-form policy to prepared gradient rows.
- [device_prepared_plan.hpp](device_prepared_plan.hpp) — Compact fixed-income plan with analytical workspace cardinality.
- [terminal_maturity.cuh](terminal_maturity.cuh) — Gradient-only views that move the last contractual fixed-income date.
