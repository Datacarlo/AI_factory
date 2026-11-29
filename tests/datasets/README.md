# Datasets tests

Checks of dataset loaders, row identifiers, receipts, catalogue selection and file formats.

## In this folder

- [artifact_io_stage_test.cpp](artifact_io_stage_test.cpp) — Verify JSON and YAML artifact serialization used by offline dataset stages.
- [catalog_contract_test.cpp](catalog_contract_test.cpp) — Validate split catalogue metadata and construction invariants.
- [dataset_loaders_test.cpp](dataset_loaders_test.cpp) — Exercise JSON loader invariants and generated-artifact validation.
- [european_implied_volatility.py](european_implied_volatility.py) — Compare implied volatilities written to the dataset against analytical examples.
- [factorized_model_loaders_test.cpp](factorized_model_loaders_test.cpp) — Every factor-only model base loads with neutral legacy correlation fields.
- [generation_checkpoint_test.cpp](generation_checkpoint_test.cpp) — Check that an interrupted generation resumes with the correct inputs and completed rows.
- [multi_asset_autocall_dataset_test.cpp](multi_asset_autocall_dataset_test.cpp) — Check the contract fields and output rows of multi-asset autocall datasets.
