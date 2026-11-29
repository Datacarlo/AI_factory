# Basis

Hermite, hinge and Laguerre functions turn the current state into regression features. The regression estimates the value of continuing at an exercise date.

## In this folder

- [feature_vector.cuh](feature_vector.cuh) — Fixed-size regression inputs and feature vectors for small device bases.
- [hermite.cuh](hermite.cuh) — Hermite bases for normalized Gaussian continuation states.
- [hinge.cuh](hinge.cuh) — Piecewise-linear hinge bases with compile-time knot sets.
- [laguerre.cuh](laguerre.cuh) — Laguerre bases used by small Longstaff-Schwartz regressions.
