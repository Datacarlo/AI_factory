# Sampling · Catalog templates

These templates produce catalogue entry points. They select the inputs and call the shared generation routines for the indicated pricing or sampling method.

## In this folder

- [generator.cpp.tpl](generator.cpp.tpl) — Generate the C++ entry point for this dataset recipe.
- [model_parameter_json.cuh.tpl](model_parameter_json.cuh.tpl) — Write model parameter values into the sample JSON.
- [recipe_support.cuh.tpl](recipe_support.cuh.tpl) — Collect the inputs needed to run the sampling recipe.
- [sample_generated_launch_lambda.cuh.tpl](sample_generated_launch_lambda.cuh.tpl) — Construct the call that launches generated sample paths.
- [sample_generated_n_factor_launch_lambda.cuh.tpl](sample_generated_n_factor_launch_lambda.cuh.tpl) — Launch samples using the finite-factor lift.
