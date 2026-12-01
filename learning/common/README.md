# Shared learning code

The [fast-pricing](../fast_pricing/README.md) and [generative](../gan/README.md) guides explain the objectives and how a network is selected.

## In this folder

- [inference.py](inference.py) exports standalone PyTorch models with their input conventions.

- [data/](data/) — Read datasets and prepare tensors for training.
- [networks/](networks/) — Build and select shared PyTorch networks.
- [training/](training/) — Compute losses and derivatives.
- [terminal_samples.py](terminal_samples.py) — Read terminal observations for generative models.
- [`__init__.py`](__init__.py) — Python package for shared learning utilities.
- [environment.py](environment.py) — Technical training environment without host names or device indices.
- [io.py](io.py) — I/O and collection paths shared by neural-network catalogues.
