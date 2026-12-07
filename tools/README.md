# Generation tools

Use these tools to go from a catalogue recipe to a JSON dataset. Run the commands from the repository root.

## In this folder

- [datasets/](datasets/) — Select a recipe, build its generator and check the resulting JSON.
- [run_generator.py](run_generator.py) — Run a single generator target.
- [codegen/](codegen/) — Generate the C++ bindings between models, products and pricing methods.
- [pricing/](pricing/) — Assemble pricing inputs and run the chosen engine.
- [sampling/](sampling/) — Generate parameter rows and model observations.
- [notebooks/](notebooks/) — Prepare the financial definitions in the standalone network tutorials.
- [cuda/](cuda/) — Shared CUDA utilities for generation tools.

Use the [catalogue controller](datasets/generate_catalog.py) to select generators and the [compatibility checker](datasets/check_dataset_compatibility.py) to verify outputs. The [dataset file guide](datasets/schemas/README.md) explains the metadata.
