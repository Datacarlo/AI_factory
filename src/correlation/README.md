# Brownian correlation

A correlation dataset specifies a matrix and the ordering of its factors. Applying its triangular factor to independent standard normals produces correlated Brownian shocks. The ordering matters when an asset has both spot and volatility drivers. See the [transformation](correlated_brownian.cuh) and [multi-asset engine](../multi_asset/README.md).

## In this folder

- [correlated_brownian.cuh](correlated_brownian.cuh) — Fixed-consumption correlated Gaussian shocks shared by multi-asset paths.
- [dataset.cpp](dataset.cpp) · [dataset.hpp](dataset.hpp) — Read and validate parameter rows.
