# Pricing templates

The code generator fills these templates with a model, product and pricing method. The resulting bindings call the corresponding numerical engine.

## In this folder

- [closed_form/](closed_form/) — Evaluate analytical prices.
- [longstaff_schwartz/](longstaff_schwartz/) — Estimate continuation values at exercise dates.
- [markovian/](markovian/) — Simulate the next state from the current state.
- [rough/](rough/) — Simulate models with Volterra memory.
