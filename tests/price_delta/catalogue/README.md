# Spot delta tests for catalogue pricing functions

These tests compare public price and spot-delta launchers on matching inputs.

## In this folder

- [fixtures/](fixtures/) — Shared input cases for the checks in this directory.
- [public_launcher_parity_cuda_test.cu](public_launcher_parity_cuda_test.cu) — Bounded public catalogue coverage, with production-path LSM checks on three models.
