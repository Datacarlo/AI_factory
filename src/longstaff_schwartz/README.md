# Early exercise by least squares

A holder compares the immediate exercise payoff with the value of waiting. Simulate states on the exercise dates, then work backwards from maturity. At each earlier date, regress discounted future cash flows on functions of the current state. The fitted continuation value determines whether the holder exercises.

For an American option this uses a numerical exercise grid. A Bermudan swaption uses the dates allowed by its contract. On exercise, only the remaining swap payments enter its value. The basis and fitted exercise boundary affect the estimate. American and Bermudan gradient recipes specify whether the bumped paths retain their exercise times or reapply the fitted regression policy. See the [two replays](price_gradients/README.md).

The regression method follows [Longstaff and Schwartz (2001)](https://doi.org/10.1093/rfs/14.1.113).

## In this folder

- [basis/](basis/) · [linear_solver.cuh](linear_solver.cuh) — Build regression features and fit continuation values.
- [exercise_decision.cuh](exercise_decision.cuh) — Compare immediate exercise with continuation.
- [launch.cuh](launch.cuh) · [launch.cu](launch.cu) — Launch the pricing stages and manage their CUDA resources.
- [longstaff_schwartz_kernels.cuh](longstaff_schwartz_kernels.cuh) — Run the backward exercise calculation on the GPU.
- [price_gradients/](price_gradients/) — Replay the fitted exercise policy or exercise dates under a bump.
- [concepts.cuh](concepts.cuh) — Compile-time contracts for shared Longstaff-Schwartz execution.
- [execution_plan.cuh](execution_plan.cuh) — Pricing-policy adaptation over the common memory-aware batch planner.
- [frozen_date_delta_kernels.cuh](frozen_date_delta_kernels.cuh) — Reuse the central exercise decisions to estimate paired spot-delta moments.
- [frozen_exercise_trace.cuh](frozen_exercise_trace.cuh) — Compact central exercise decisions retained for frozen-policy replay.
- [host_progress.cuh](host_progress.cuh) — Report completed Longstaff–Schwartz batches to the caller.
- [regression_status.cuh](regression_status.cuh) — Typed regression outcomes and per-row diagnostics for Longstaff-Schwartz.
- [small_linear_regressor.cuh](small_linear_regressor.cuh) — Compile-time small-basis normal-equation regression for LSM kernels.
- [workspace.cuh](workspace.cuh) · [workspace.cu](workspace.cu) — Host-side workspace layout and memory-aware batch planning for LSM pricers.
