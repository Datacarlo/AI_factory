# Datasets tests

Checks of dataset loaders, row identifiers, receipts, catalogue selection and file formats.

## In this folder

### Parameter and pricing rows

- [numerical_replay_test.cpp](numerical_replay_test.cpp) — Check row selection across batch boundaries, partial resumes and failed secondary passes.
- [dataset_loaders_test.cpp](dataset_loaders_test.cpp) — Exercise JSON loader invariants and generated-artifact validation.
- [european_implied_volatility.py](european_implied_volatility.py) — Compare implied volatilities written to the dataset against analytical examples.
- [factorized_model_loaders_test.cpp](factorized_model_loaders_test.cpp) — Every factor-only model base loads with neutral legacy correlation fields.
- [multi_asset_autocall_dataset_test.cpp](multi_asset_autocall_dataset_test.cpp) — Check the contract fields and output rows of multi-asset autocall datasets.
- [multi_asset_rate_price_dataset_test.cpp](multi_asset_rate_price_dataset_test.cpp) — Check the rate input and row mapping in a multi-asset price dataset.
- [parameter_row_sampling_test.cpp](parameter_row_sampling_test.cpp) — Verify deterministic uniform and Cartesian row sampling for dataset generators.
- [rough_sabr_dataset_loader_test.cpp](rough_sabr_dataset_loader_test.cpp) — Host-only validation of the rough-SABR model dataset boundary.

### File formats and publication

- [artifact_io_stage_test.cpp](artifact_io_stage_test.cpp) — Verify JSON and YAML artifact serialization used by offline dataset stages.
- [parameter_dataset_stage_test.cpp](parameter_dataset_stage_test.cpp) — Verify model-parameter dataset assembly and metadata serialization.
- [price_dataset_stage_test.cpp](price_dataset_stage_test.cpp) — Verify price-dataset row assembly, references and publication metadata.
- [price_delta_dataset_stage_test.cpp](price_delta_dataset_stage_test.cpp) — Check paired native artifacts and fail-before-write behavior without CUDA.
- [sample_dataset_stage_test.cpp](sample_dataset_stage_test.cpp) — Verify model-sample dataset assembly and observable metadata serialization.
- [test_artifact_publication.py](test_artifact_publication.py) — Check artifact publication, interruption recovery and preservation of edits.
- [test_dataset_provenance.py](test_dataset_provenance.py) — Published metadata tracks current content, without freezing historic code bytes.
- [test_metadata_schemas.py](test_metadata_schemas.py) — Minimal checks for recipe and generation metadata.

### Catalogue, checkpoints and progress

- [catalog_contract_test.cpp](catalog_contract_test.cpp) — Validate split catalogue metadata and construction invariants.
- [generation_checkpoint_test.cpp](generation_checkpoint_test.cpp) — Check that an interrupted generation resumes with the correct inputs and completed rows.
- [test_generator_inventory.py](test_generator_inventory.py) — Check the build target for each dataset, basket inputs and the row mask of two-pass replays.
- [test_catalog_generation.py](test_catalog_generation.py) — Check catalogue staging and resume without CUDA or independent references.
- [test_catalog_layout.py](test_catalog_layout.py) — Check catalogue paths for datasets and trained networks.
- [test_catalog_selection.py](test_catalog_selection.py) — Check generic catalog selection and targeted compilation.
- [test_generation_progress.py](test_generation_progress.py) — Check the read-only display for dataset campaign progress.
- [test_public_catalog_inventory.py](test_public_catalog_inventory.py) — Small structural checks for the public catalogue.
