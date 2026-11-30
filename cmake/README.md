# Build the pricing library

Use CMake 3.20 or later, a C++20 compiler and CUDA Toolkit 12.9.x or 13.2.x. The build also uses nlohmann-json, Python, PyYAML and jsonschema. The Volterra FFT targets require MathDx with cuFFTDx.

From the repository root, set the GPU architecture and MathDx installation for your machine. This example targets SM 89.

```sh
cmake -S . -B build -G Ninja -DCUDA_WORKBENCH_ARCHITECTURES=89 -DAI_FACTORY_MATHDX_ROOT=/path/to/mathdx
cmake --build build --target ai_factory_host_tests
ctest --test-dir build -R '^dataset_catalog$' --output-on-failure
```

Run `cmake --build build --target help` to list available targets. This directory registers the [library](../src/README.md), [catalogue generators](../catalog/README.md) and [tests](../tests/README.md). The [presets](../CMakePresets.json) give examples of compiler and dependency paths.

## In this folder

- [AIFactoryRuntime.cmake](AIFactoryRuntime.cmake) · [AIFactoryTargets.cmake](AIFactoryTargets.cmake) — Define shared libraries and build targets.
- [AIFactoryCatalog.cmake](AIFactoryCatalog.cmake) — Register generators from the catalogue.
- [AIFactoryTests.cmake](AIFactoryTests.cmake) — Register the checks available through CTest.
- [generated/](generated/) — Generated build inventories for the pricing and simulation bindings.
- [AIFactoryHomogeneousMultiAsset.cmake](AIFactoryHomogeneousMultiAsset.cmake) — Register the homogeneous five-equity generators with CIR discounting.
- [AIFactoryMultiAsset.cmake](AIFactoryMultiAsset.cmake) — Register the joint-model pricing targets.
- [AIFactoryMultiAssetNovember27.cmake](AIFactoryMultiAssetNovember27.cmake) — Register the five-equity generators with CIR or Vasicek discounting.
- [AIFactoryProductShards.cmake](AIFactoryProductShards.cmake) — Register the product subsets used by Cartesian pricing datasets.
- [price_gradients](price_gradients) — Build modules for sensitivity targets and their tests.
