# Training a fast pricer

A fast pricer takes model and contract parameters and predicts a price. The same PyTorch routine trains networks on prices alone or on prices and their sensitivities.

## Inputs and split

A run uses up to 100,000 rows. Larger datasets are sampled without replacement. Model groups are kept together when splitting into training, validation and test sets. Paired runs share their split and initialization. Fit all normalizations and noise filters on training rows.

Each recipe lists its input order. Times are in years. Contractual observation intervals stay in the inputs even when they have no derivative. An American exercise grid is a numerical setting. Fixed coordinates can be dropped. CEV, SABR and rough SABR retain their varying spot.

When spot varies, the equity pipeline resolves quoted contract levels to absolute levels where required. Fixed-income networks retain the quoted spread or ratio. For their gradients the chain rule accounts for the quote adjustment needed to hold the absolute contract fixed. For K = qF this gives dq = −q dF/F. For K = q + F it gives dq = −dF.

## Objective

Price-only training minimizes mean squared error on standardized prices. Sobolev training adds λ times the gradient loss. Autodifferentiation gives the network sensitivities. Each target is converted to standardized input and price units.

For coordinate j, Rj = Σ SE² / Σ g² on training rows. Keep coordinates with Rj ≤ 0.04. Analytical gradients without sampling error remain eligible. A zero target with positive error is excluded. For each retained coordinate, divide the gradient error by the training RMS of its standardized targets. The denominator has a floor of 10% of the median positive RMS and an absolute minimum of 0.000001. Sum the mean squared errors and divide by the number of eligible coordinates before filtering.

See the [supervision implementation](supervision.py) and [Huge and Savine](https://arxiv.org/abs/2005.02347).

## Networks and selection

Small uses 3 × 64 hidden units, medium 4 × 128 and large 4 × 512, all with SiLU activations. Each size has a price-only run. Gradient datasets also have three Sobolev runs per size.

Adam starts at 0.001 with batches of 1,024. Validation price RMSE selects the checkpoint. The learning rate halves on a plateau of ten epochs, down to 0.000001. Early stopping uses patience 40 after at least 50 epochs, with a limit of 500. Evaluate the selected checkpoint on test and report price and gradient errors separately.

The downloadable `model.pt` loads with `torch.jit.load`. It includes input and output normalization. Read its embedded `metadata.json` for the financial model, contract, input order, architecture and training objective.

## Sobolev weights by product

Each product uses the three weights below. The recipe records the weight used by each Sobolev network.

| Asset class | Product | Target λ |
| --- | --- | --- |
| Equity | European options and all other equity products by default | 0.1, 1, 10 |
| Equity | American calls and puts | 0.01, 0.1, 1 |
| Fixed income | Caplets and floorlets | 0.1, 1, 10 |
| Fixed income | European payer and receiver swaptions | 0.01, 0.1, 1 |
| Fixed income | Bermudan payer and receiver swaptions | 0.001, 0.01, 1 |
| Fixed income | Calls and puts on zero-coupon bonds | 0.01, 0.1, 1 |
| Fixed income | Up-and-out calls on zero-coupon bonds | 0.0001, 0.001, 0.01 |

Both Bermudan replays use the same weight grid. Compare their price RMSE on common held-out contracts. Identify the replay whenever reporting a gradient error.

## Train a network

This example trains a medium Heston call pricer on prices and gradients with λ = 1. Download the pricing JSON and its model and product JSONs. Place them under the paths listed in the [pricing recipe](../../catalog/single_asset/equity/markovian/heston/price_gradients/european_calls/heston_01__european_calls_01__01_cartesian_shard00_price_gradient/recipe.yaml) (`output.path` and `inputs`).

From the repository root, with PyTorch and CUDA available, run the [training recipe](../../catalog/fast_pricers/single_asset/equity/markovian/heston/price_gradients/european_calls/heston_01__european_calls_01__01_cartesian_shard00_price_gradient/medium/sobolev_lambda_1/recipe.yaml):

```sh
dataset=heston_01__european_calls_01__01_cartesian_shard00_price_gradient
python "catalog/fast_pricers/single_asset/equity/markovian/heston/price_gradients/european_calls/$dataset/medium/sobolev_lambda_1/training.py"
```

Use `--resume` with the same data and configuration to restore the optimizer, scheduler and shuffle state.

## In this folder

- [train.py](train.py) — Train one price or Sobolev network.
- [run_catalog.py](run_catalog.py) — Run successive recipes for a dataset while keeping its training tensors in memory.
- [campaign.py](campaign.py) — Schedule and resume experiments across datasets and training settings.
- [catalogue.py](catalogue.py) — Create catalogue entries for a source pricing dataset.
- [recipes.py](recipes.py) — Read a network recipe and export the trained fast pricer.
- [config.py](config.py) — Load experiment settings from YAML or JSON.
- [data.py](data.py) — Build model and contract inputs from single-asset pricing rows.
- [fixed_income.py](fixed_income.py) — Convert fixed-contract sensitivities to the quoted coordinates used by the network.
- [subsample.py](subsample.py) — Select rows reproducibly across model IDs and core or stress products.
- [batches.py](batches.py) — Transfer prepared tensors to the training device and construct batches.
- [supervision.py](supervision.py) — Use training data to filter noisy derivatives and scale the gradient loss.
- [representations.py](representations.py) — Apply pricing-specific input and output representations around the network.
- [engine.py](engine.py) — Train the network and select its checkpoint on validation data.
- [metrics.py](metrics.py) — Measure price and gradient prediction errors.
- [compare.py](compare.py) — Compare two runs on the same held-out rows.
- [predict.py](predict.py) — Load a trained network with its input order and normalization.
- [io.py](io.py) — Locate fast-pricer recipes and output files.
- [`__init__.py`](__init__.py) — Python package for fast-pricer training.
