# Code generation for price sensitivities

The manifest declares sensitivity coordinates. The strategy map and bump overrides select how to compute them. The renderer writes the matching bindings.

## In this folder

- [manifest.py](manifest.py) — Derive the implemented gradient integration surface from existing pricing bindings.
- [bump_overrides.json](bump_overrides.json) — Dataset-specific bump sizes and sensitivity rules.
- [coverage.py](coverage.py) — Inventory Markovian pricing bindings and their published derivative orders.
- [render.py](render.py) — Render gradient wrappers from complete engine-owned C++ templates.
- [strategy_map.py](strategy_map.py) — Equity strategy decisions for diagonal Hessians and first-order gradients.
- [`__init__.py`](__init__.py) — Python package for sensitivity binding generation.
