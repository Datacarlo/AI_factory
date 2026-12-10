# Model tutorials

Download the notebook and trained model from the same model page. Place the two files in one folder, open the notebook in Jupyter and run its cells in order. The examples run on CPU.

- **Fast pricers** price three contracts and compute each price’s sensitivity to the network inputs with PyTorch autograd. Look under `fast_pricers/equity/` or `fast_pricers/fixed_income/` for the model, curve when applicable, and product. The section after the contract payoff lists the price sensitivities used by the Sobolev loss. Price-only networks use the same tutorial and learn from prices alone.
- **Generative models** draw terminal distributions for three sets of parameters and compute the pathwise sensitivities of one draw from each. Look under `GANS/` for the model. The G2 example plots each of the two factors.

Use the downloaded `.pt` file with its matching notebook. The weights include the input order, normalization and model description.

Fast pricer notebooks are named `<model>_<product>[_<curve>].ipynb`. Generative model notebooks are named `gan_<model>.ipynb`.

The Datacarlo delivery lists the downloadable model and notebook pairs in `notebooks/pairs.json`.
