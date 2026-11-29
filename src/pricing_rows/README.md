# From a row to a contract

Each candidate identifies its model, product and optional curve or correlation matrix. The recipe specifies how to combine these inputs.

- **Aligned** inputs advance together. Row 7 of one table is paired with row 7 of the other.
- **Cartesian** inputs make all combinations. For example, 10 correlations and 100 products give 1,000 pairs for each aligned set of models.

A recipe may select a subset or reject a resolved contract. Published row IDs count accepted observations. For Monte Carlo, the original candidate index determines the row seed, so rejection does not shift later paths.

## In this folder

- [row_index_plan.hpp](row_index_plan.hpp) · [row_index_plan.cuh](row_index_plan.cuh) — Compile a combination of datasets and select its source rows.
- [price_construction.cuh](price_construction.cuh) · [result_index.cuh](result_index.cuh) — Represent aligned or Cartesian pricing rows and decode their indices.
- [device_inputs.cuh](device_inputs.cuh) — Pass model and contract arrays to the GPU.
