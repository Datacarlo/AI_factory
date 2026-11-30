# Catalogue

Choose a collection to find its generation or training recipes.

## In this folder

| Entry | What it contains |
| --- | --- |
| [Parameters](parameters/README.md) | Model inputs, contract terms, yield curves and correlation matrices. |
| [Samples](samples/README.md) | Simulated observations for equity and interest rate models. |
| [Single asset](single_asset/README.md) | Prices and sensitivities for equity and interest rate contracts. |
| [Multi asset](multi_asset/README.md) | Prices for contracts on several correlated assets. |
| [Fast pricers](fast_pricers/README.md) | Networks that predict a contract price. |
| [Generative models](gan/README.md) | Networks that sample terminal outcomes. |
| [manifest.json](manifest.json) | Look up dataset identifiers, catalogue entries and output paths. |

Each entry has a recipe and a script. For datasets, run the C++ generator. For networks, run the Python training script. A completed entry also has a generation record with checksums. Download the data and trained models from the [project website](https://mlp.lpma.math.upmc.fr/).
