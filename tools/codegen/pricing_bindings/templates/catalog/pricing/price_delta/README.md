# Catalog · Pricing · price and spot delta templates

These templates produce catalogue entry points. They select the inputs and call the shared generation routines for the indicated pricing or sampling method.

## In this folder

- [generator.cpp.tpl](generator.cpp.tpl) — Generate the C++ entry point for this dataset recipe.
- [prepared_generator.cpp.tpl](prepared_generator.cpp.tpl) — Generate prices and spot deltas from prepared inputs.
- [volterra_generator.cpp.tpl](volterra_generator.cpp.tpl) — Dispatch the rough-model recipe to the Volterra pricing engine.
