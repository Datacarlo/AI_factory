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

- [model/](model/) · [product/](product/) — Check model transitions and contractual payoffs.
- [simulation/](simulation/) · [sampling/](sampling/) · [volterra/](volterra/) — Exercise path generation, random draws and rough volatility algorithms.
- [longstaff_schwartz/](longstaff_schwartz/) · [price_gradients/](price_gradients/) · [price_delta/](price_delta/) — Check early exercise, sensitivities and spot deltas.
- [datasets/](datasets/) · [learning/](learning/) — Check dataset conventions and training code.
