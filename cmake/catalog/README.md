# Dataset executables

The [inventory reader](../../tools/datasets/generator_inventory.py) translates the [dataset manifest](../../catalog/manifest.json) and recipes into CMake targets. The Python runner reads the same inventory. Adding another series of an existing product needs no new target list.

## In this folder

- [Generators.cmake](Generators.cmake) registers parameter, sample and pricing targets and lists the enabled ones in the build directory.
- [MultiAsset.cmake](MultiAsset.cmake) links the equity and interest-rate loaders named by the basket inputs.
- [NumericalProfiles.cmake](NumericalProfiles.cmake) isolates numerical options for each generator. For a two-pass replay, the recipe identifies both methods and the checksum of the row mask. The second pass is compiled separately so its options stay local.

[Build instructions](../)
