# Test targets

Build `ai_factory_host_tests` for host checks or `ai_factory_cuda_tests` for GPU checks. Use `ctest --test-dir build -N` to see registered tests before running them.

## In this folder

- [Host.cmake](Host.cmake) registers dataset, configuration and catalogue checks.
- [CUDA.cmake](CUDA.cmake) registers simulation, model and payoff tests. FFT tests require MathDx.
- [PriceGradients.cmake](PriceGradients.cmake) checks sensitivity selection, numerical replay and derivative calculations.

[Test sources](../../tests/) · [Build instructions](../)
