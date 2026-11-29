# Equity prices and spot deltas

These routines evaluate a price and its spot sensitivity. They couple spot paths for Monte Carlo and reuse exercise decisions for early-exercise products.

## In this folder

- [closed_form_policy.cuh](closed_form_policy.cuh) — Centered spot bumping of an existing closed-form policy, without new analytics.
- [coupled_spot_paths.cuh](coupled_spot_paths.cuh) — Adapt a model-owned three-state transition to the shared price-delta observer.
- [frozen_exercise_paths.cuh](frozen_exercise_paths.cuh) — Spot reconstruction at a recorded exercise: scale a spot or replay coupled paths.
- [multiplicative_spot_path.cuh](multiplicative_spot_path.cuh) — Reuse a central multiplicative path, including its variance and jump draws.
- [path_product_observers.cuh](path_product_observers.cuh) — Three payoff observers freeze independently while their shared schedule continues.
- [path_product_policy.cuh](path_product_policy.cuh) — Compose coupled spot paths with existing product handlers and paired payoffs.
- [spot_bump.cuh](spot_bump.cuh) — Relative full-width spot bumps and paired payoff results; no RNG ownership.
