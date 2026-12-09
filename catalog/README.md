# Catalogue

Choose a collection to find the recipe for a downloadable dataset or trained network. The supporting parameter datasets are available from the pages of the results that use them.

A pricing dataset uses `<model>_<product>_<series>.json`. A fitted curve follows the product name. For example, `hull_white_caplets_nelson_siegel_01.json` is the first Hull–White caplet dataset with a Nelson–Siegel curve. The filename stem is the JSON `database_id`. The header identifies the source datasets.

## In this folder

| Entry | What it contains |
| --- | --- |
| [Parameters](parameters/README.md) | Model inputs, contract terms, yield curves and correlation matrices. |
| [Samples](samples/README.md) | Simulated observations for equity and interest rate models. |
| [Equity](equity/README.md) | Equity prices and sensitivities, grouped by model and product. |
| [Fixed income](fixed_income/README.md) | Interest-rate prices and sensitivities, including curve-dependent contracts. |
| [Multi asset](multi_asset/README.md) | Prices for contracts on several correlated assets. |
| [Fast pricers](fast_pricers/README.md) | Networks that predict a contract price. |
| [Generative models](gan/README.md) | Networks that sample terminal outcomes. |
| [manifest.json](manifest.json) | Look up dataset identifiers, catalogue entries and output paths. |

Each entry has a recipe and a script. For datasets, run the C++ generator. For networks, run the Python training script. Each entry includes a generation record with the input and output checksums. Download the data and trained models from the [project website](https://mlp.lpma.math.upmc.fr/).
