# Price sensitivity tests

Checks that sensitivity plans, bumped valuations and published derivatives agree across numerical engines.

## In this folder

- [american_cuda_test.cu](american_cuda_test.cu) — Check central prices and spot deltas when replaying Heston American exercise decisions.
- [american_cuda_test_support.cuh](american_cuda_test_support.cuh) — Shared execution and parity checks for device-prepared American sensitivities.
- [bates_american_kernel_cuda_test.cu](bates_american_kernel_cuda_test.cu) — Bates American sensitivities: frozen-policy replay and jump-event coupling.
- [bates_kernel_cuda_test.cu](bates_kernel_cuda_test.cu) — Bates terminal aggregation, event coupling and diagonal sensitivities.
- [bermudan_swaption_cuda_test.cu](bermudan_swaption_cuda_test.cu) — Frozen-policy Bermudan sensitivities across fixed-income pricing paths.
- [bond_barrier_first_cuda_test.cpp](bond_barrier_first_cuda_test.cpp) — First-order CRN checks for a grid-monitored zero-coupon bond barrier call.
- [central_work_cuda_test.cu](central_work_cuda_test.cu) — Count the work performed by the compact (row, sensitivity) terminal kernel.
