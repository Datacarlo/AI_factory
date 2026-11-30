# Price-gradient dataset files

The Python contract describes the sensitivity fields. The C++ dataset interface reads or writes the corresponding pricing observations.

## In this folder

- [contract.py](contract.py) — Check a price-gradient dataset against its recipe and launch plan.
- [dataset.hpp](dataset.hpp) · [dataset.cpp](dataset.cpp) — Validate the sensitivity rows and write their dataset and metadata.
- [`__init__.py`](__init__.py) — Python package for sensitivity dataset tools.
