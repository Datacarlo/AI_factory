# Generating prices and sensitivities

These generation routines connect pricing recipes to sensitivity engines. Separate entry points handle rough models and mixed sensitivity requests.

## In this folder

- [generation.cuh](generation.cuh) — Shared offline gradient execution with native batching, CRN seeds and durable channels.
- [mixed_generation.cuh](mixed_generation.cuh) — Generate the selected mixed second derivatives.
- [rough_generation.cuh](rough_generation.cuh) — Generate first-order rough-model sensitivities in batches that can be resumed.
- [sensitivity_execution.cuh](sensitivity_execution.cuh) — Run sensitivities directly or share valuations across scenarios.
