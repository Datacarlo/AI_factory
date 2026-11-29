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

| Responsibility | File |
| --- | --- |
| Render artifacts and compare outputs | [`generate.py`](generate.py) |
| Declare models and sample generators | [`sample_manifest.py`](sample_manifest.py) |
| Declare equity products and bindings | [`manifest.py`](manifest.py) |
| Resolve model, curve, product, engine and recipe capabilities | [`capability_manifest.py`](capability_manifest.py) |
| Declare first-order sensitivities and selected strategies | [`price_gradients/manifest.py`](price_gradients/manifest.py) |
| Supply C++ and recipe bodies | [`templates/`](templates/) |
| Record generated-file hashes | [`cmake/generated/PricingCapabilityManifest.json`](../../../cmake/generated/PricingCapabilityManifest.json) |

Edit the corresponding manifest or template, regenerate, then run the comparison above. Keep existing Philox reservations when retiring a catalogue entry so that other datasets retain their seeds.
