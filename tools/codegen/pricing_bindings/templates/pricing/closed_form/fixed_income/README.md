# Pricing · Closed form · Fixed income templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [affine_one_factor/](affine_one_factor/) — One-factor affine bond pricing.
- [affine_two_factor/](affine_two_factor/) — Two-factor affine bond pricing.
- [curve_fitted_one_factor/](curve_fitted_one_factor/) — Fit a one-factor rate model to the initial curve.
- [curve_fitted_two_factor/](curve_fitted_two_factor/) — Fit a two-factor rate model to the initial curve.
- [price_gradients/](price_gradients/) — Prepare parameter bumps and evaluate sensitivities.
