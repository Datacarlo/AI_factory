# Build the pricing library

To run a notebook or train a network from an existing dataset, use [the learning code](../learning/) directly. CMake builds the C++ and CUDA library, dataset generators and tests.

## Build one generator

Use CMake 3.20 or later, a C++20 compiler, CUDA 12.9.x or 13.2.x and nlohmann-json. The catalogue uses Python 3 and PyYAML. The [generator runner](../tools/run_generator.py) also checks the metadata with jsonschema.

Run these commands from the repository root. Replace `89` with your GPU architecture.

```sh
cmake -S . -B build -G Ninja -DCUDA_WORKBENCH_ARCHITECTURES=89
cmake --build build --target generate_heston_european_calls_01 --parallel 2
```

This compiles the Heston call generator and its dependencies. Running the generator is a separate step. See [the recipe](../catalog/equity/markovian/heston/european_calls/heston_european_calls_01/) before starting a full simulation.

- See `build/generators.txt` for the generators available in this build.
- For Volterra FFT and multi-asset prices, add `-DAI_FACTORY_MATHDX_ROOT=/path/to/mathdx` at configuration. The directory must contain `include/cufftdx.hpp` from cuFFTDx 1.6.1.
- For a library build without Python, set `-DAI_FACTORY_BUILD_CATALOG=OFF -DBUILD_TESTING=OFF`.
- The [presets](../CMakePresets.json) describe specific GPU installations. Check compiler paths and tuning settings before reusing one.

## Verify the build

```sh
cmake --build build --target ai_factory_host_tests --parallel 2
ctest --test-dir build -R '^(dataset_catalog|generator_inventory)$' --output-on-failure
```

The [catalogue manifest](../catalog/manifest.json) lists the available datasets. Each recipe supplies its inputs and any numerical replay profile. Reconfigure after adding new leaves. A missing generator, conflicting name or invalid replay mask stops configuration.

## In this folder

- [configuration/](configuration/) selects the compiler, GPU architecture, launch settings and optional FFT support.
- [libraries/](libraries/) defines the libraries shared by generators and tests.
- [catalog/](catalog/) registers the dataset executables and isolates numerical variants.
- [tests/](tests/) groups host, CUDA and sensitivity tests.
- [generated/](generated/) records which model and product combinations the library implements.
