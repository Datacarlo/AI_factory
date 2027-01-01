# Generating prices and sensitivities

These generation routines connect pricing recipes to sensitivity engines. Separate entry points handle rough models and mixed sensitivity requests.

## In this folder

- [generation.cuh](generation.cuh) — Shared offline gradient execution with native batching, CRN seeds and durable channels.
- [mixed_generation.cuh](mixed_generation.cuh) — Generate the selected mixed second derivatives.
- [numerical_replay.cuh](numerical_replay.cuh) — Combine historical and corrected rows while preserving their original seeds and batch offsets.
- [rough_generation.cuh](rough_generation.cuh) — Generate first-order rough-model sensitivities in batches that can be resumed.
- [sensitivity_execution.cuh](sensitivity_execution.cuh) — Run sensitivities directly or share valuations across scenarios.

## Replaying a repaired dataset

The recipe names the numerical profile. If two versions were used, the generator includes a frozen row mask in `numerical_rows.hpp`. A set bit selects the second version for that result ID, after any contract filtering.

Build the catalogue target with CMake. It compiles both versions from the same source. The secondary pass computes complete rows, including prices, gradients and their standard errors. The primary pass computes the remaining rows and writes a single ordered dataset. Only completed output batches enter the checkpoint.
