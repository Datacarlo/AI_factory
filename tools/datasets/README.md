# Dataset files

Use the [catalogue controller](generate_catalog.py) to build or run a generator. Use the [compatibility checker](check_dataset_compatibility.py) to check the output against its recipe and generation record. The [file guide](schemas/README.md) describes the fields you will find in the JSON.

## In this folder

- [generate_catalog.py](generate_catalog.py) — Select, compile and run catalogue generators.
- [price_dataset.cpp](price_dataset.cpp) · [sample_dataset.cpp](sample_dataset.cpp) — Write price and sample datasets.
- [european_implied_volatility.hpp](european_implied_volatility.hpp) — Resolve European quotes and add implied volatility to the pricing rows.
- [check_dataset_compatibility.py](check_dataset_compatibility.py) · [schemas/](schemas/) — Check output against its recipe and read the metadata conventions.
- [price_gradients/](price_gradients/) — Construct datasets that also report sensitivities.
