# Data

Read financial dataset rows, encode dates and contract coordinates, and prepare reusable numerical arrays for training.

## In this folder

- [contracts.py](contracts.py) — Method-independent tensor contracts for learning datasets.
- [cache.py](cache.py) — Prepare large pricing JSON files as compact memory-mapped tensor arrays.
- [calendar.py](calendar.py) — Contractual time inputs for single-asset fast pricers.
- [conventions.py](conventions.py) — Coordinate conversions declared by generic published data conventions.
- [json_stream.py](json_stream.py) — Incrementally read a top-level JSON array without materializing the file.
- [references.py](references.py) — Resolve and join model, curve and product rows referenced by price data.
- [selection.py](selection.py) — Stable held-out splits and nested random training subsets.
