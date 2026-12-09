# Fast-pricer recipes

Choose a dataset under [equity](equity/) or [fixed income](fixed_income/), then a network size and training objective. Price-only training fits the observed prices. Sobolev training also fits eligible price sensitivities, with a weight λ specified in the recipe.

Each entry has a short training script and its settings. The [training guide](../../learning/fast_pricing/README.md) explains the inputs, objective and validation. The [inventory](manifest.json) lists the available recipes.

The exported checkpoint is named `fast_pricer_<dataset-id>_<size>_<lambda>.pt`. The tutorial opens this file directly.

## In this folder

- [equity/](equity/) — Equity training recipes grouped by dataset, network size and objective.
- [fixed_income/](fixed_income/) — Interest-rate training recipes, including curve-dependent models.
- [manifest.json](manifest.json) — Index of the training recipes.
