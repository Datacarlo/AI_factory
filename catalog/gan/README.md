# Generative-model recipes

Choose a model under [equity](equity/) or [fixed income](fixed_income/). Each network learns a terminal distribution from simulated samples. To draw several outcomes for the same parameters and maturity, vary the latent noise.

Each model folder contains its training script, recipe and generation record. The recipe identifies the IID training dataset. See the [training guide](../../learning/gan/README.md) for the network and its validation, or browse the [recipe inventory](manifest.json).

The exported checkpoint is named `gan_<model>.pt`. The tutorial opens this file directly.

## In this folder

- [equity/](equity/) — Conditional generators for terminal equity observations.
- [fixed_income/](fixed_income/) — Conditional generators for terminal interest rate observations.
- [manifest.json](manifest.json) — Index of the training recipes.
