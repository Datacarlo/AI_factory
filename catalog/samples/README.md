# Sample datasets

Choose [equity](equity/) or [fixed income](fixed_income/), then a model. Each row records the sampled parameters, observation times and simulated values. The public collection draws new parameters for each simulation.

The filename and JSON header use the same model-specific ID, for example `heston_samples_01`. Each result ID identifies one observation within that file.

The recipe lists the parameter bounds. Its C++ generator produces the observations used to train the [conditional generative models](../gan/README.md).

## In this folder

- [equity/](equity/) — Terminal equity prices sampled across parameters and maturities.
- [fixed_income/](fixed_income/) — Terminal short-rate model observations.
