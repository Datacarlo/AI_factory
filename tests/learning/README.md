# Learning tests

Tests of model inputs, gradient supervision and the training recipes for fast pricers and generative models.

## In this folder

- [test_fast_pricer_catalog.py](test_fast_pricer_catalog.py) — Catalogue relocation, shared entry points and local model publication paths.
- [test_fixed_income_coordinates.py](test_fixed_income_coordinates.py) — A rate bump holds both absolute contract levels fixed.
- [test_gan_catalog.py](test_gan_catalog.py) — Check the training split, data transforms and export of a catalogue generator.
- [test_gradient_coordinate_weights.py](test_gradient_coordinate_weights.py) — Check gradient weights and the treatment of a fixed spot input.
- [test_notebook_definitions.py](test_notebook_definitions.py) — Check that the standalone tutorials match the equations and inputs in the source READMEs.
- [test_pricing_reader_contract.py](test_pricing_reader_contract.py) — Regression coverage for compact price-gradient publications.
