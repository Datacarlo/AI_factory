# Pricing and model-sample code generation

These tools connect supported models and products to the pricing library. They generate the C++ entry points, recipes and CMake targets. Numerical algorithms, schedules and payoffs remain in [`src/`](../../../src/README.md).

## Generate and verify

```sh
python3 tools/codegen/pricing_bindings/generate.py --family all --output .
python3 tools/codegen/pricing_bindings/generate.py \
  --family all --output /tmp/ai_factory-pricing-bindings --compare-root .
```

The comparison checks generated files in the repository. Handwritten model, curve, product and correlation parameter generators are outside this codegen inventory. The generator preserves timestamps for unchanged files.

## In this folder

- [generate.py](generate.py) — Render generated bindings and compare them with the checked-in files.
- [manifest.py](manifest.py) — Declare equity contracts and their pricing bindings.
- [capability_manifest.py](capability_manifest.py) — Match a model, contract, curve and numerical method to a recipe.
- [sample_manifest.py](sample_manifest.py) — Declare model sampling capabilities.
- [price_gradients/](price_gradients/) — Declare and render sensitivity bindings and their replay strategies.
- [product_payoff.py](product_payoff.py) — Describe payoff edge cases shared by price and sensitivity recipes.
- [product_quote.py](product_quote.py) — Read the strike and barrier conventions from a product recipe.
- [templates/](templates/) — C++ and recipe templates filled by the code generator.

The [generated capability manifest](../../../cmake/generated/PricingCapabilityManifest.json) records file hashes. After an edit, regenerate and run the comparison above. Preserve existing Philox reservations when retiring a catalogue entry.
