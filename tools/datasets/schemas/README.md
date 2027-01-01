# Reading a dataset

**Samples** pair model parameters and maturity with simulated values. **Single-asset pricing rows** give the model parameters, product parameters, optional curve, price and available sensitivities. **Multi-asset rows** start with an integer `id`, the zero-based position in `results`. Earlier releases use the position in `results` implicitly. Each entry of `model_ids` selects a row in its own asset parameter table, in header order. Product, rate, curve and correlation IDs select rows in their respective tables when applicable.

## Units and uncertainty

The JSON header gives the time and quote conventions. One year is 252 business days. Maturities are given in days. When present, `product.maturity_years` is a sensitivity per year. A strike of 1.05 quoted relative to the initial spot means 105% of that spot. A rate spread uses the unit named in the contract.

For Monte Carlo results, the standard error measures sampling uncertainty in the estimated mean. A gradient standard error refers to its sensitivity estimate. Neither measures time-grid bias or model error.

European equity call and put datasets outside Black–Scholes also report annualized Black–Scholes implied volatility as a decimal. The solver uses the reported central price. It returns zero at expiry or at or below discounted intrinsic value. At the upper price bound it inverts just below the bound.

## Recipe and generation record

The recipe specifies the method, inputs and selection. With rejection, the candidate count can exceed the published row count. The [row mapping](../../../src/pricing_rows/README.md) explains how to reconstruct the selection.

`pricing_method` identifies how the price is computed.

| Value | Method |
|---|---|
| `closed_form` | Evaluate a pricing formula without sampling paths. |
| `monte_carlo` | Average discounted payoffs over simulated paths. |
| `least_squares_monte_carlo` | Estimate continuation values by regression to decide when to exercise. |

An exact simulation step can still be part of a Monte Carlo calculation. The `sensitivity` section describes how gradients are computed.

A generation record lists status, inputs, output, hardware and software where applicable. It records SHA-256 checksums for the data files. Use the [compatibility checker](../check_dataset_compatibility.py) to verify a downloaded dataset.

## In this folder

- [recipe.schema.yaml](recipe.schema.yaml) — Fields describing the requested dataset and its generation settings.
- [generation.schema.yaml](generation.schema.yaml) — Fields recording the completed run and its outputs.
- [campaign.schema.yaml](campaign.schema.yaml) — Fields used to describe a group of generation jobs.
