# Fast-pricer recipes

Choose a dataset under [single asset](single_asset/), then a network size and training objective. Price-only training fits the observed prices. Sobolev training also fits eligible price sensitivities, with a weight λ specified in the recipe.

Each entry has a short training script and its settings. The [training guide](../../learning/fast_pricing/README.md) explains the inputs, objective and validation. The [inventory](manifest.json) lists the available recipes.

The exported checkpoint is named `fast_pricer_<dataset-id>_<size>_<lambda>.pt`. The tutorial opens this file directly.

## In this folder

- [single_asset/](single_asset/) — Training recipes grouped by source dataset, network size and objective.
- [manifest.json](manifest.json) — Index of the training recipes.
