# Fast pricers

Each single-asset pricing dataset has a training campaign for three feedforward architectures. A price-only dataset yields three networks. A price-and-gradient dataset yields twelve: one price-only fit and three Sobolev fits per architecture. All networks predict prices from the financial inputs listed in their recipe.

## Network sizes

| Network | Hidden layers | Units per hidden layer | Activation |
| --- | ---: | ---: | --- |
| Small | 3 | 64 | SiLU |
| Medium | 4 | 128 | SiLU |
| Large | 4 | 512 | SiLU |

## Gradient noise filter

Monte Carlo bumping estimates a sensitivity from a difference of simulated prices. When sampling noise is large relative to that sensitivity, its estimate gives an unreliable target for Sobolev training.

For derivative $j$ on training row $i$, let $G_{ij}$ be the sensitivity estimate and $e_{ij}$ its Monte Carlo standard error. Compute one ratio over the full training split $I$:

```math
R_j = \frac{\sum_{i\in I} e_{ij}^2}{\sum_{i\in I} G_{ij}^2}.
```

Keep derivative $j$ when $R_j \le 0.04$. This allows an RMS standard error of up to 20% of the RMS sensitivity. Above the threshold, omit that derivative from the gradient loss on every row. The input and all price targets remain in training.

If all training estimates for a derivative are zero, keep it only if all its standard errors are zero. Closed-form derivatives with no sampling error bypass the filter. [Filter implementation](supervision.py)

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

For a batch of $B$ rows with standardized inputs $x_i$ and prices $y_i$, the network minimizes

```math
\mathcal{L} = \frac{1}{B}\sum_{i=1}^{B}\big(f(x_i)-y_i\big)^2
+ \frac{\lambda}{Bd}\sum_{i=1}^{B}\sum_{j\in J}
  \left(\frac{\partial_j f(x_i)-g_{ij}}{a_j}\right)^2.
```

With $\lambda=0$ only prices supervise the network. For positive $\lambda$, autodifferentiation supplies the predicted sensitivities. The targets $g_{ij}$ are in standardized units. Each scale $a_j$ is the training RMS of that sensitivity, subject to a floor. The set $J$ contains the derivatives retained by the noise filter. The denominator $d$ counts eligible derivatives before filtering. [Gradient scaling](supervision.py) · [Sobolev training](https://arxiv.org/abs/1706.04859) · [Differential machine learning](https://arxiv.org/abs/2005.02347)

| Product | Positive Sobolev weights $\lambda$ |
| --- | --- |
| Equity, except the cases below | 0.1, 1, 10 |
| Variance Gamma digitals and asset-or-nothing calls | 0.001, 0.01, 0.1 |
| Variance Gamma asset-or-nothing puts | 0.0001, 0.0003, 0.001 |
| American equity options | 0.01, 0.1, 1 |
| Caplets and floorlets | 0.1, 1, 10 |
| European swaptions and European options on zero-coupon bonds | 0.01, 0.1, 1 |
| CIR++ Bermudan receiver, flat curve and frozen policy | 0.0001, 0.0003, 0.001 |
| Other Bermudan swaptions | 0.001, 0.01, 1 |
| Up-and-out calls on zero-coupon bonds | 0.0001, 0.001, 0.01 |

## Example · Heston European call

The medium network trained with $\lambda=1$ gives the following price for a one-year call with $S_0=K=1$. The row follows the order in the exported model's input metadata.

```python
# Dividend yield, vol of vol, initial variance, kappa, rho, rate, theta, maturity in years, strike
x = torch.tensor([[0.01, 0.35, 0.04, 2.0, -0.7, 0.03, 0.04, 1.0, 1.0]])
model(x).item()  # 0.085179
```

Download the PyTorch model and its companion notebook into the same folder. The notebook prices three contracts and uses PyTorch autograd to differentiate each price with respect to the named inputs. For example, the last input in this Heston call is the strike. [Heston call model and notebook](https://mlp.lpma.math.upmc.fr/#/fast_pricers/equity/markovian/heston/european_calls/heston_european_calls_01/medium/sobolev_lambda_1)

```python
inputs = x.detach().requires_grad_(True)
prices = model(inputs).flatten()
sensitivities, = torch.autograd.grad(prices.sum(), inputs)
print(sensitivities[0, -1].item())  # First contract, derivative with respect to strike
```

## Train a network

From the repository root, with the input files in the locations specified by the recipe:

```sh
dataset=heston_european_calls_01
python "catalog/fast_pricers/equity/markovian/heston/european_calls/$dataset/medium/sobolev_lambda_1/training.py"
```

A public recipe reads published data. A recipe in `catalog_unpublished/` prefers staged files and uses the published version for unchanged inputs. Use `--snapshot published` or `--snapshot unpublished` to choose explicitly.

The run writes weights, metrics and a new receipt under `work/learning/fast_pricing/<snapshot>/`. Pass `--output-root` to use another directory. The original catalogue and downloads stay unchanged.

Each catalogue entry contains the training program (`training.py`), its settings (`recipe.yaml`) and a record of the completed run (`generation.yaml`). [Training catalogue](../../catalog/fast_pricers/README.md)

## In this folder

- [Heston European call notebook](heston_european_calls.ipynb) — Load a checkpoint, price three contracts and compute input sensitivities.
- [train.py](train.py), [engine.py](engine.py) — Training entry point, optimization and checkpoint selection.
- [data.py](data.py), [fixed_income.py](fixed_income.py), [subsample.py](subsample.py), [batches.py](batches.py) — Input coordinates, fixed-income sensitivity conversion, row selection and batches.
- [representations.py](representations.py), [supervision.py](supervision.py) — Input and price transformations, derivative filtering and weighting.
- [metrics.py](metrics.py), [compare.py](compare.py), [predict.py](predict.py) — Evaluation, paired comparisons and inference.
- [catalogue.py](catalogue.py), [recipes.py](recipes.py), [config.py](config.py), [io.py](io.py) — Catalogue entries, recipe settings, paths and model export.
- [run_catalog.py](run_catalog.py), [campaign.py](campaign.py) — Run and resume sets of training recipes.
- [Package entry point](__init__.py).
