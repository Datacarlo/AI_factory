# Fast pricers

Each single-asset pricing dataset has a training campaign for three feedforward architectures. A price-only dataset yields three networks. A price-and-gradient dataset yields twelve: one price-only fit and three Sobolev fits per architecture. All networks predict prices from the financial inputs listed in their recipe.

## Network sizes

| Network | Hidden layers | Units per hidden layer | Activation |
| --- | ---: | ---: | --- |
| Small | 3 | 64 | SiLU |
| Medium | 4 | 128 | SiLU |
| Large | 4 | 512 | SiLU |

## Training pipeline

| Setting | Catalogue configuration |
| --- | --- |
| Data | Up to 100,000 rows, sampled without replacement. Training, validation and test target 80%, 10% and 10%. Rows sharing a model parameter group stay together. |
| Inputs and targets | Model, contract and optional curve parameters. Times are in years. Standardization and gradient filtering use the training split. |
| Optimizer | Adam, batch size 1,024, initial learning rate $10^{-3}$. |
| Learning-rate schedule | Monitor validation price RMSE each epoch. Halve the rate on a plateau with patience 10 and a minimum rate of $10^{-6}$. |
| Stopping and selection | Stop after 40 epochs without significant improvement, from epoch 50 onward. Maximum 500 epochs. Keep the lowest validation price RMSE. |

Paired price-only and Sobolev runs share their split and initialization. Price RMSE and gradient RMSE are measured separately on the held-out test set.

## Training objective

For standardized inputs $x$ and price $y$, the network minimizes

```math
\mathcal L = \operatorname{MSE}(f(x), y)
+ \frac{\lambda}{d}\sum_{j\in J}
  \operatorname{mean}_i\!\left[
    \left(\frac{\partial_j f(x_i)-g_{ij}}{a_j}\right)^2
  \right].
```

With $\lambda=0$ only prices supervise the network. For positive $\lambda$, autodifferentiation supplies the predicted sensitivities. The targets $g_{ij}$ are in standardized units. Each scale $a_j$ is the training RMS of that sensitivity, subject to a floor.

Of the $d$ eligible coordinates, $J$ contains the derivatives retained for supervision. For Monte Carlo labels the filter retains coordinate $j$ when the sum of squared standard errors divided by the sum of squared targets is at most 0.04 across training rows. Closed-form derivatives without sampling error remain eligible. The implementation specifies the RMS floor and zero-target convention. [Gradient scaling and filtering](supervision.py) · [Sobolev training](https://arxiv.org/abs/1706.04859) · [Differential machine learning](https://arxiv.org/abs/2005.02347)

| Product | Positive Sobolev weights $\lambda$ |
| --- | --- |
| Equity, except American options | 0.1, 1, 10 |
| American equity options | 0.01, 0.1, 1 |
| Caplets and floorlets | 0.1, 1, 10 |
| European swaptions and European options on zero-coupon bonds | 0.01, 0.1, 1 |
| Bermudan swaptions, both exercise replays | 0.001, 0.01, 1 |
| Up-and-out calls on zero-coupon bonds | 0.0001, 0.001, 0.01 |

## Example · Heston European call

The medium network trained with $\lambda=1$ gives the following price for a one-year call with $S_0=K=1$. The row follows the order in the exported model's input metadata.

```python
# Dividend yield, vol of vol, initial variance, kappa, rho, rate, theta, maturity in years, strike
x = torch.tensor([[0.01, 0.35, 0.04, 2.0, -0.7, 0.03, 0.04, 1.0, 1.0]])
model(x).item()  # 0.085179
```

Download the PyTorch model and its companion notebook into the same folder. The notebook reads the input names and units, loads the model and prices three contracts. [Heston call model and notebook](https://mlp.lpma.math.upmc.fr/#/fast_pricers/single_asset/equity/markovian/heston/price_gradients/european_calls/heston_01__european_calls_01__01_cartesian_shard00_price_gradient/medium/sobolev_lambda_1)

## Train a network

From the repository root, with the input files in the locations specified by the recipe:

```sh
dataset=heston_01__european_calls_01__01_cartesian_shard00_price_gradient
python "catalog/fast_pricers/single_asset/equity/markovian/heston/price_gradients/european_calls/$dataset/medium/sobolev_lambda_1/training.py"
```

Each catalogue entry contains the training program (`training.py`), its settings (`recipe.yaml`) and a record of the completed run (`generation.yaml`). [Training catalogue](../../catalog/fast_pricers/README.md)

## In this folder

- [train.py](train.py), [engine.py](engine.py) — Training entry point, optimization and checkpoint selection.
- [data.py](data.py), [fixed_income.py](fixed_income.py), [subsample.py](subsample.py), [batches.py](batches.py) — Input coordinates, fixed-income sensitivity conversion, row selection and batches.
- [representations.py](representations.py), [supervision.py](supervision.py) — Input and price transformations, derivative filtering and weighting.
- [metrics.py](metrics.py), [compare.py](compare.py), [predict.py](predict.py) — Evaluation, paired comparisons and inference.
- [catalogue.py](catalogue.py), [recipes.py](recipes.py), [config.py](config.py), [io.py](io.py) — Catalogue entries, recipe settings, paths and model export.
- [run_catalog.py](run_catalog.py), [campaign.py](campaign.py) — Run and resume sets of training recipes.
- [Package entry point](__init__.py).
