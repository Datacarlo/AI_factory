# Pricing library

A price combines a model, a contract and a numerical method. For example, a Heston call uses the [Heston dynamics](model/equity/markovian/heston/README.md) and a [European payoff](product/european_option/). Its dataset recipe selects the pricing engine.

## In this folder

- **Models** — [Markovian equity](model/equity/markovian/README.md), [rough equity](model/equity/rough/README.md) and [short rates](model/fixed_income/README.md).
- **Contracts** — [payoffs and exercise](product/README.md), [dates](schedule/README.md) and [yield curves](curve/README.md).
- **Pricing** — [closed forms](fixed_income/README.md), [Monte Carlo](monte_carlo/README.md), [early exercise](longstaff_schwartz/README.md) and [several correlated assets](multi_asset/README.md).
- **Sensitivities** — [finite differences and analytical derivatives](price_gradients/README.md), [common random numbers](monte_carlo/price_gradients/README.md) and [early-exercise replay](longstaff_schwartz/price_gradients/README.md).

The [catalogue](../catalog/README.md) pairs these components to generate datasets.
