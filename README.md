# AI Factory

AI Factory provides financial datasets and neural networks for quantitative finance. Use a fast pricer to value a contract, or a generative model to draw terminal outcomes. The project also publishes the prices, sensitivities and simulations used to train them.

**[Browse the datasets and trained models](https://mlp.lpma.math.upmc.fr/)** · **[Find a generation or training recipe](catalog/README.md)**

## In this folder

| Entry | What you can do |
| --- | --- |
| [Catalogue](catalog/README.md) | Find the inputs, settings and script for a particular dataset or network. |
| [Pricing library](src/README.md) | Read the model equations, payoff definitions and numerical methods. |
| [Learning](learning/README.md) | Train a fast pricer on prices and gradients, or a generator on simulated samples. |
| [References](articles/README.md) | Find the papers behind the models, simulation schemes and training methods. |
| [Tools](tools/README.md) | Generate a dataset and check its contents. |
| [Build modules](cmake/README.md) | Find the CMake definitions for libraries, generators and tests. |
| [Tests](tests/README.md) | Check model dynamics, payoffs and training code. |
| [CMakeLists.txt](CMakeLists.txt) · [CMakePresets.json](CMakePresets.json) | Configure the project and select a build preset. |
| [.gitattributes](.gitattributes) · [.gitignore](.gitignore) | Set Git file-handling rules and local exclusions. |

## Example — A European call under Heston

This example connects the pricing library, the catalogue and the training code for one contract.

1. [Read the Heston model](src/model/equity/markovian/heston/README.md) to see how spot and variance evolve.
2. [Read the European payoff](src/product/european_option/README.md) to see how the quoted strike becomes a cash payment.
3. [Open the pricing recipe](catalog/single_asset/equity/markovian/heston/price_gradients/european_calls/heston_01__european_calls_01__01_cartesian_shard00_price_gradient/recipe.yaml) to find the model and contract inputs, Monte Carlo settings and sensitivity rules for 100,000 calls.
4. [Open the fast-pricer recipe](catalog/fast_pricers/single_asset/equity/markovian/heston/price_gradients/european_calls/heston_01__european_calls_01__01_cartesian_shard00_price_gradient/medium/sobolev_lambda_1/recipe.yaml) to see which inputs the network receives and how it learns from those prices and gradients. The [training example](learning/fast_pricing/README.md#train-a-network) runs this recipe.
