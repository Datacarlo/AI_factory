# Financial models

Each model page gives the dynamics, the dataset field names and the transition used in pricing. Time is measured in years. Equity rates and dividend yields are continuously compounded. Curve-fitted short-rate models take their initial discount curve as a separate input. The [product](../product/README.md) determines how that state becomes a payment.

## In this folder

- [equity/](equity/) — Spot dynamics, volatility processes and jumps.
- [fixed_income/](fixed_income/) — Short-rate processes and bond-pricing formulas.
