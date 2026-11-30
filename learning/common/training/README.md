# Training

The derivative and loss functions compare predictions with price and sensitivity targets during training.

## In this folder

- [derivatives.py](derivatives.py) — Automatic differentiation helpers shared by training and evaluation.
- [losses.py](losses.py) — Composable training objectives and penalties.
- [`__init__.py`](__init__.py) — Expose the shared loss functions and their registry.
