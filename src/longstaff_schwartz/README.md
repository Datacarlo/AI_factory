# Early exercise by least squares

A holder compares the immediate exercise payoff with the value of waiting. Simulate states on the exercise dates, then work backwards from maturity. At each earlier date, regress discounted future cash flows on functions of the current state. The fitted continuation value determines whether the holder exercises.

For an American option this uses a numerical exercise grid. A Bermudan swaption uses the dates allowed by its contract. On exercise, only the remaining swap payments enter its value. The basis and fitted exercise boundary affect the estimate. American and Bermudan gradient recipes specify whether the bumped paths retain their exercise times or reapply the fitted regression policy. See the [two replays](price_gradients/README.md).

The regression method follows [Longstaff and Schwartz (2001)](https://doi.org/10.1093/rfs/14.1.113).

## In this folder

- [basis/](basis/) · [linear_solver.cuh](linear_solver.cuh) — Build regression features and fit continuation values.
- [exercise_decision.cuh](exercise_decision.cuh) — Compare immediate exercise with continuation.
- [launch.cuh](launch.cuh) · [longstaff_schwartz_kernels.cuh](longstaff_schwartz_kernels.cuh) — Run the backward exercise calculation on the GPU.
- [price_gradients/](price_gradients/) — Replay the fitted exercise policy or exercise dates under a bump.
