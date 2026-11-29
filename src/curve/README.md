# Yield curves

The initial curve gives a discount factor for each maturity. With continuous compounding, a zero rate z(T) gives P(0,T) = exp(−T z(T)). A fitted short-rate model reproduces these discount factors at time zero.

## In this folder

- [Flat](flat/README.md). One continuously compounded rate at all maturities.
- [Nelson–Siegel](nelson_siegel/README.md). A level, slope and curvature use one decay timescale.
- [Svensson](svensson/README.md). A second curvature coefficient and timescale allow another bend in the curve.

Set x = T/τ, A(x) = (1 − exp(−x))/x and B(x) = A(x) − exp(−x), with A(0) = 1. Nelson–Siegel uses z = β₀ + β₁ A(x) + β₂ B(x). Svensson adds β₃ B(T/τ₂) and uses τ₁ in the first three terms.
