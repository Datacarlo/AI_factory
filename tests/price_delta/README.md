# Price and spot delta tests

Checks of prices and spot deltas, organized by pricing method. The support header provides shared CUDA test utilities.

## In this folder

- [catalogue/](catalogue/) — Check delta results from public pricing entry points.
- [closed_form/](closed_form/) — Compare with analytical spot deltas.
- [longstaff_schwartz/](longstaff_schwartz/) — Check deltas under frozen exercise replay.
- [monte_carlo/](monte_carlo/) — Check the central price and paired Monte Carlo paths.
- [cuda_test_support.cuh](cuda_test_support.cuh) — Allocate test inputs on the GPU and check results.
