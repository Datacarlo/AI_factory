# Sampling · Rough · finite-factor lift templates

The sampling generator fills these templates with a model and its simulator. The resulting bindings launch sample generation for that model.

## In this folder

- [model_binding.cuh.tpl](model_binding.cuh.tpl) · [model_binding.cu.tpl](model_binding.cu.tpl) — Expose the model sampler and connect it to the shared simulation engine.
- [rough_heston_binding.cu.tpl](rough_heston_binding.cu.tpl) — Connect rough Heston sampling to its finite-factor dynamics.
