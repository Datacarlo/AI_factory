# Learning

Choose the output you want. Both training routines use PyTorch and read the dataset specified in a catalogue recipe.

## In this folder

| Goal | Training data | Start here |
| --- | --- | --- |
| Predict a price | Prices, optionally with sensitivities | [Fast pricing](fast_pricing/README.md) |
| Draw a terminal outcome | Simulations with known parameters and maturity | [Conditional generative models](gan/README.md) |

[Common utilities](common/) handle dataset reading and numerical transforms. Each trained network has its own [catalogue entry](../catalog/README.md).
