# Early-exercise spot delta tests

Checks of spot bumps when early-exercise paths or stopping decisions are replayed.

## In this folder

- [frozen_exercise_cuda_test.cu](frozen_exercise_cuda_test.cu) — Check exercise at issue and maturity, and compare frozen-exercise deltas with refitted regressions.
- [frozen_path_replay_kernel_cuda_test.cu](frozen_path_replay_kernel_cuda_test.cu) — Check CEV spot delta when the exercise date is held fixed, including paths absorbed at zero.
