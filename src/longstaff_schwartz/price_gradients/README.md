# Early-exercise sensitivities

For an [American equity option](../../product/american_option/README.md) or a [Bermudan swaption](../../product/bermudan_swaption/README.md), both replays start from the same central price and fitted exercise rule. The difference arises when an input changes.

## Frozen exercise time

**frE.** Record the exercise time on each central path. On the bumped path, value the contract at that same exercise date. Belomestny, Milstein and Schoenmakers use the same stopping time and Brownian draws for the central and two bumped paths when estimating Bermudan deltas. [Finite-difference estimator, §3.2, Eq. (3.5)](https://doi.org/10.1007/s10203-009-0101-z)

## Frozen regression policy

**frP.** Keep the central regression coefficients. At each allowed date, compare bumped exercise and continuation values using the bumped state. A path can then exercise at a different date. Capriotti, Jiang and Macrina discuss holding regression coefficients fixed and compare delta and vega under fixed and flexible exercise boundaries. [Bermudan Greeks, §3.1 and Fig. 4](https://doi.org/10.3233/AF-170201)

## Comparing the datasets

Compare prices on the same held-out contracts. When comparing gradient errors, identify the replay used as the target. The catalogue records the convention for both the dataset and its fast pricers.

The central exercise rule is fitted by [Longstaff–Schwartz regression](https://doi.org/10.1093/rfs/14.1.113).

## In this folder

- [frozen_replay_node_graph/](frozen_replay_node_graph/) — Evaluate bumped exercise scenarios under a frozen replay rule.
- [device_prepared_exact_transition_frozen_exercise_replay.cuh](device_prepared_exact_transition_frozen_exercise_replay.cuh) — Exact-transition sensitivity nodes replayed over the canonical LSM calendar.
- [device_prepared_fixed_step_frozen_exercise_replay.cuh](device_prepared_fixed_step_frozen_exercise_replay.cuh) — Fixed-step row-local sensitivity nodes replayed to one frozen exercise date.
- [device_prepared_frozen_exercise_nodes.cuh](device_prepared_frozen_exercise_nodes.cuh) — Shared bounded-node storage for fixed and exact frozen-exercise replays.
- [device_prepared_frozen_exercise_replay.cuh](device_prepared_frozen_exercise_replay.cuh) — Compatibility include for the explicitly named fixed-step replay policy.
- [device_prepared_frozen_replay_kernels.cuh](device_prepared_frozen_replay_kernels.cuh) — Frozen-replay moments for device-prepared first and diagonal sensitivities.
- [device_prepared_launcher.cuh](device_prepared_launcher.cuh) — Compose compact sensitivity inputs with the common frozen-exercise LSM engine.
- [device_prepared_plan.hpp](device_prepared_plan.hpp) — Compact sensitivity plan for a fixed early-exercise calendar.
- [execution_plan.cuh](execution_plan.cuh) — Memory-planning helpers specific to selected frozen-exercise gradients.
- [exercise_replay.cuh](exercise_replay.cuh) — Shared stopping-policy conventions for Longstaff-Schwartz sensitivities.
- [exercise_replay_strategy.hpp](exercise_replay_strategy.hpp) — Host-visible choice of stopping-rule replay for early-exercise sensitivities.
- [workspace.cuh](workspace.cuh) — Selected-gradient additions to the common Longstaff-Schwartz workspace.
