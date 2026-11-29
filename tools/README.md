# Generation tools

Use these tools to go from a catalogue recipe to a JSON dataset. Run the commands from the repository root.

## In this folder

| Task | Tool |
| --- | --- |
| Select, build and run a generator | [Catalogue controller](datasets/generate_catalog.py) |
| Launch a single configured target | [Generator launcher](run_generator.py) |
| Check a JSON and its generation record | [Compatibility checker](datasets/check_dataset_compatibility.py) |
| Read the file conventions | [Dataset metadata](datasets/schemas/README.md) |
| Update model and product bindings | [Code generation](codegen/pricing_bindings/README.md) |

Run `python3 tools/datasets/generate_catalog.py --help` for selection and execution options. The [pricing](pricing/) and [sampling](sampling/) folders connect these tools to the [numerical library](../src/README.md).
