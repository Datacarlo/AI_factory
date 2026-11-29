# Training a conditional generator

The generator takes financial parameters, maturity and five independent uniform draws. It returns a terminal outcome. Repeat the draw at fixed parameters to estimate a density. For equities the output is the terminal spot. For G2 the two terminal factors are generated jointly.

## Training

Each catalogue model uses three million independent parameter–outcome pairs. Both networks have three hidden layers of 256 units with Softplus activations. They optimize the [classical logistic adversarial objective](https://arxiv.org/abs/1406.2661). A batch contains 2,000 observations. Each generator update follows five discriminator updates.

Both Adam optimizers start at 0.0001. Validate the moving-average generator each epoch. Halve the learning rate after two validations without significant improvement. Stop after six such validations once nine epochs have elapsed, or at epoch 53. Keep the lowest validation score.

## Validation and test

The reference archive contains 128 validation settings and 128 test settings, with parameter tuples held apart from training. Each setting has two independent sets of 8,192 native simulations. One gives the comparison distribution. The other measures how much two samples from the simulator itself can differ.

The validation score averages two terms across settings. The first is Wasserstein distance divided by the reference standard deviation. The second is 0.1 times the absolute log ratio of generated to reference standard deviation. Lower is better. The reserved test set is evaluated after checkpoint selection.

## Run the Heston recipe

```sh
python catalog/gan/equity/markovian/heston/samples_02/training.py
```

Use the source dataset and the reference archive named by the recipe to reproduce training. Inference only needs the model and its inputs.

## In this folder

- [train.py](train.py) · [engine.py](engine.py) — Launch training and update the generator and discriminator.
- [data.py](data.py) · [references.py](references.py) — Prepare observations and reference samples for evaluation.
- [networks.py](networks.py) · [objectives.py](objectives.py) — Define the networks and their adversarial objectives.
- [evaluate.py](evaluate.py) · [sample.py](sample.py) — Evaluate a checkpoint or draw new conditional samples.
