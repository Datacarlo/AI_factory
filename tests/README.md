# Tests

The tests cover model transitions, payoffs, sensitivities, exercise decisions and dataset files. CUDA tests exercise the pricing engines on a GPU. The Python tests cover recipes, data readers and neural-network training.

From a configured and built checkout:

```sh
ctest --test-dir build -N
ctest --test-dir build --output-on-failure
```

To check the learning catalogue with Python, install PyTorch, NumPy, PyYAML, pytest and jsonschema, then run:

```sh
python -m pytest tests/learning/test_gan_catalog.py tests/learning/test_fast_pricer_catalog.py
```

See the [build instructions](../cmake/README.md) and [test registrations](../cmake/AIFactoryTests.cmake).

## In this folder

- [common/](common/) — Shared checks for model dynamics and pricing-row indices.
- [model/](model/) — Check model transitions and analytical prices.
- [product/](product/) — Check payoff definitions and contract conventions.
- [simulation/](simulation/) — Check joint path simulation and cross-asset dependence.
- [sampling/](sampling/) — Check sample generation and the interpretation of model parameters.
- [volterra/](volterra/) — Check FFT convolution and finite-factor approximations.
- [longstaff_schwartz/](longstaff_schwartz/) — Check regression, exercise and replay.
- [price_gradients/](price_gradients/) — Check selected derivatives and their finite-difference scenarios.
- [price_delta/](price_delta/) — Check paired price and spot-delta calculations.
- [datasets/](datasets/) — Check dataset construction, metadata and publication.
- [learning/](learning/) — Check dataset preparation and neural-network training.
- [cuda/](cuda/) — Check CUDA execution utilities.
- [numerical/](numerical/) — Check numerical primitives against reference calculations.
