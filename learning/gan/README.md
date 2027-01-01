# Conditional generative models

The catalogue provides one conditional GAN per financial model specified without an external yield curve. Each GAN learns a terminal distribution from three million independent parameter–outcome pairs. The financial conditions $c$ comprise the model parameters and maturity. At fixed $c$, independent noise draws produce independent generated outcomes. The observable is terminal spot for equity models and the joint terminal factors for G2.

## Training pipeline

| Setting | Catalogue configuration |
| --- | --- |
| Networks | Generator and discriminator each use three hidden layers of 256 units with Softplus activations ($\beta=10$). The generator takes five independent uniform draws in addition to the conditions. |
| Optimizer | Adam for both networks, initial learning rate $10^{-4}$, betas $(0.5, 0.9)$. |
| Batch and updates | 2,000 observations per batch. Five discriminator updates per generator update. |
| Validation | Evaluate the exponential moving average of the generator every epoch, with decay 0.99. Keep the lowest validation score. |
| Learning-rate schedule | Halve both learning rates after two validations without significant improvement. Minimum rate $10^{-6}$. |
| Early stopping | Stop after six validations without significant improvement, from epoch 9 onward. Maximum 53 epochs. |

## Training objective

Let $Y$ be a simulator observation and $\widehat Y=G(c,Z)$ a generated observation at the same conditions. The discriminator $D(c,y)$ estimates the probability that $y$ came from the simulator. The conditional GAN uses a logistic discriminator loss and a non-saturating generator loss:

```math
\begin{aligned}
\mathcal L_D &= -\mathbb E[\log D(c,Y)]-\mathbb E[\log(1-D(c,\widehat Y))],\\
\mathcal L_G &= -\mathbb E[\log D(c,\widehat Y)].
\end{aligned}
```

[Adversarial objectives](objectives.py) · [Goodfellow et al., GAN](https://arxiv.org/abs/1406.2661) · [Mirza and Osindero, conditional GAN](https://arxiv.org/abs/1411.1784) · [Abbas-Turki and Grenard, financial distributions](https://github.com/AurelienGrenard/GAN-SDE/blob/main/Generative%20Adversarial%20Networks%20for%20Financial%20Distributions.pdf)

## Validation and test

For each of 128 held-out validation conditions, compare 8,192 generated outcomes with 8,192 reference simulations. The checkpoint score averages the following quantity over conditions and output coordinates:

```math
\frac{W_1(\mathrm{generated},\mathrm{reference})}{s_{\mathrm{ref}}}
+ 0.1\left|\log\frac{s_{\mathrm{gen}}}{s_{\mathrm{ref}}}\right|.
```

Here $W_1$ is the empirical Wasserstein distance for one output coordinate, and $s$ denotes its sample standard deviation. A second independent reference sample measures simulator-to-simulator variation. Final evaluation uses 128 separate test conditions. [Evaluation metrics](metrics.py)

## Example · Heston terminal spot

For $S_0=1$, the following one-year condition and noise vectors produce one terminal spot. Keeping the conditions fixed and drawing fresh noise samples the same conditional distribution.

```python
# Kappa, vol of vol, theta, rho, initial variance, maturity in years
c = torch.tensor([[2.0, 0.30, 0.02, -0.65, 0.02, 1.0]])
z = torch.tensor([[0.2, 0.4, 0.6, 0.8, 0.5]])
model(c, z).item()  # 1.033469
```

Download the PyTorch generator and its companion notebook into the same folder. The notebook draws terminal-spot densities for three variance settings. For one sample from each, it holds the latent noise fixed and uses autograd to compute the derivative of the generated spot with respect to each conditioning input. [Heston generator and notebook](https://mlp.lpma.math.upmc.fr/#/gan/equity/markovian/heston)

## Run the Heston recipe

From the repository root, with the sample dataset and reference archive specified in the [recipe](../../catalog/gan/equity/markovian/heston/recipe.yaml):

```sh
python catalog/gan/equity/markovian/heston/training.py
```

A public recipe reads published data. A recipe in `catalog_unpublished/` prefers staged files and uses the published version for unchanged inputs. Use `--snapshot published` or `--snapshot unpublished` to choose explicitly.

The run writes weights, metrics and a new receipt under `work/learning/gan/<snapshot>/`. Pass `--output-root` to use another directory. The original catalogue and downloads stay unchanged.

Each catalogue entry contains the training program (`training.py`), its settings (`recipe.yaml`) and a record of the completed run (`generation.yaml`). [Generative-model catalogue](../../catalog/gan/README.md)

## In this folder

- [Heston terminal spot notebook](gan_heston.ipynb) — Draw samples and compute their pathwise sensitivities.
- [train.py](train.py), [engine.py](engine.py), [watch.py](watch.py) — Training entry point, optimization, checkpointing and progress.
- [data.py](data.py), [models.py](models.py) — Training pairs, model-specific conditions and target observables.
- [networks.py](networks.py), [noise.py](noise.py), [objectives.py](objectives.py) — Network architectures, latent draws and adversarial losses.
- [references.py](references.py), [reference_adapter.py](reference_adapter.py), [reference_kernel.cu](reference_kernel.cu) — Reference samples from the native simulator.
- [metrics.py](metrics.py), [evaluate.py](evaluate.py), [sample.py](sample.py) — Distributional scores, held-out evaluation and inference.
- [catalogue.py](catalogue.py), [recipes.py](recipes.py), [config.py](config.py) — Catalogue entries, training settings and model export.
- [Package entry point](__init__.py).
