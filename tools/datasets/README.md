# Dataset files

Use the [catalogue controller](generate_catalog.py) to build or run a generator. Use the [compatibility checker](check_dataset_compatibility.py) to check the output against its recipe and generation record. The [file guide](schemas/README.md) describes the fields you will find in the JSON.

## In this folder

- [generate_catalog.py](generate_catalog.py) — Select, build and run catalogue generators.
- [catalog_layout.py](catalog_layout.py) — Locate catalogue entries and their input and output files.
- [check_dataset_compatibility.py](check_dataset_compatibility.py) — Check an output dataset against its recipe and generation record.
- [watch_generation_progress.py](watch_generation_progress.py) — Read progress from a running generation campaign.
- [schemas/](schemas/) — Field definitions for dataset metadata.
- [metadata_schemas.py](metadata_schemas.py) — Load the metadata schemas and validate documents.
- [metadata_format.py](metadata_format.py) — Format recipe and generation metadata.
- [dataset_provenance.py](dataset_provenance.py) — Record and verify dataset identities and checksums.
- [refresh_generation.py](refresh_generation.py) — Refresh a generation record after an edit to its recipe or dataset.
- [artifact_io.hpp](artifact_io.hpp) · [artifact_io.cpp](artifact_io.cpp) — Read and write dataset files and metadata.
- [artifact_publication.py](artifact_publication.py) — Publish staged files and recover interrupted publications.
- [json_header.hpp](json_header.hpp) — Order dataset identifiers, source references and conventions in JSON headers.
- [price_json.hpp](price_json.hpp) — Write the shared price row layout and decimal representation.
- [single_asset_json.hpp](single_asset_json.hpp) — Format single-asset pricing rows.
- [parameter_dataset.hpp](parameter_dataset.hpp) · [parameter_dataset.cpp](parameter_dataset.cpp) — Assemble model, curve and product parameter datasets.
- [product_shard.hpp](product_shard.hpp) — Select the reproducible product subset used by Cartesian pricing recipes.
- [sampling.hpp](sampling.hpp) · [sampling.cpp](sampling.cpp) — Draw parameter rows and construct parameter grids.
- [sample_dataset.hpp](sample_dataset.hpp) · [sample_dataset.cpp](sample_dataset.cpp) — Stream simulated samples and their metadata to disk.
- [price_dataset.hpp](price_dataset.hpp) · [price_dataset.cpp](price_dataset.cpp) — Assemble price-only datasets.
- [price_delta_dataset.hpp](price_delta_dataset.hpp) · [price_delta_dataset.cpp](price_delta_dataset.cpp) — Write paired price and spot-delta results.
- [price_gradients/](price_gradients/) — Prepare and publish price datasets with selected sensitivities.
- [european_implied_volatility.hpp](european_implied_volatility.hpp) · [enrich_european_dataset.cpp](enrich_european_dataset.cpp) — Add implied volatilities when writing European prices or enriching an existing dataset.
- [multi_asset_price_dataset.hpp](multi_asset_price_dataset.hpp) · [multi_asset_price_dataset.cpp](multi_asset_price_dataset.cpp) — Write prices with references to each asset, rate, correlation matrix and contract.
- [pricing_names.json](pricing_names.json) and [pricing_names.py](pricing_names.py) map simulation recipes to public dataset names. Reserve the next two-digit series for a new dataset with the same model, product and curve. Each reservation preserves the recipe’s original random-number stream.
- [multi_asset_specs.py](multi_asset_specs.py) — Describe the mixed-model multi-asset recipes.
- [homogeneous_multi_asset_specs.py](homogeneous_multi_asset_specs.py) — Describe the recipes for baskets of five assets from one model family.
- [homogeneous_correlation.hpp](homogeneous_correlation.hpp) — Construct correlation scenarios for homogeneous baskets.
