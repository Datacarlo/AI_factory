# Sampling templates

The sampling generator fills these templates with a model and its simulator. The resulting bindings launch sample generation for that model.

## In this folder

- [model_parameter_sampler.cuh.tpl](model_parameter_sampler.cuh.tpl) — Draw a model parameter row within the recipe bounds.
- [catalog/](catalog/) — Templates for the generator programs stored in the catalogue.
- [markovian/](markovian/) — Simulate the next state from the current state.
- [rough/](rough/) — Simulate models with Volterra memory.
