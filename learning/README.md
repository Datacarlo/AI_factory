# Learning

Choose the output you want. Both training routines use PyTorch and read the dataset specified in a catalogue recipe.

## In this folder

- [fast_pricing/](fast_pricing/) — Train a network to predict contract prices, optionally using sensitivities.
- [gan/](gan/) — Train a conditional generator to sample terminal model outcomes.
- [common/](common/) — Shared readers, data transforms, neural-network layers and training utilities.
- [`__init__.py`](__init__.py) — Python package for the training routines.

Each trained network has its own [catalogue entry](../catalog/README.md).
