# Compiler and GPU settings

Choose the target architecture with `CUDA_WORKBENCH_ARCHITECTURES`. A build for one GPU can use its own launch settings. Keep the settings from the original build when reproducing a dataset.

## In this folder

- [CUDA.cmake](CUDA.cmake) checks toolkit versions, enables C++20 and selects the target architecture.
- [Tuning.cmake](Tuning.cmake) validates block sizes and workspace limits. Its profile name follows the selected architecture unless a preset or the user supplies one.
- [MathDx.cmake](MathDx.cmake) checks the cuFFTDx headers and selects the FFT descriptor.

[Build instructions](../)
