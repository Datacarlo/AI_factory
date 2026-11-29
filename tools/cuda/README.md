# CUDA

These tools launch pricing jobs, report progress and save checkpoints. The inspection tool displays the GPU launch plan.

## In this folder

- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
- [generation_checkpoint.hpp](generation_checkpoint.hpp) — Durable host-side checkpoints for long-running offline price generators.
- [generation_progress.hpp](generation_progress.hpp) — Non-blocking sidecar progress for long-running offline CUDA generators.
- [inspect_pricing_launch_plan.cpp](inspect_pricing_launch_plan.cpp) — Inspect the same host plan used by recipes, without CUDA or dataset generation.
- [monte_carlo_generation_checkpoint.cuh](monte_carlo_generation_checkpoint.cuh) — CUDA adapter for the two-channel price/standard-error checkpoint contract.
- [pricing_launch_plan.hpp](pricing_launch_plan.hpp) — Pure host-side launch arithmetic; runtime engines own memory and kernel guards.
- [pricing_runner.cuh](pricing_runner.cuh) — Shared RAII execution pipeline for offline CUDA price generators.
- [tuning_profile.hpp](tuning_profile.hpp) — Compile-time CUDA launch profile shared by offline pricing and sampling.
