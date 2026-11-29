# Prices and sensitivities

A gradient names the input and the unit in which it changes. For example, a strike quoted as a ratio has a derivative per unit of that ratio. For a spot-relative strike, a spot bump holds the resolved strike of the central contract fixed. A range accrual instead compares normalized performance with fixed ratio bounds. A derivative with respect to a maturity coordinate describes the recipe’s time perturbation.

The recipe lists the published coordinates. Use an analytical derivative or an identity when available. Otherwise a stencil combines prices at bumped parameters. Its rule specifies an absolute or relative step and the permitted direction near a boundary. Structurally inactive coordinates can be omitted.

For simulated prices, [common random numbers](../monte_carlo/price_gradients/README.md) couple the scenarios. For early exercise the [replay convention](../longstaff_schwartz/price_gradients/README.md) also specifies what happens to the exercise decision.

## In this folder

- [configuration.hpp](configuration.hpp) · [stencil.hpp](stencil.hpp) — Select the parameters to bump and define finite-difference nodes.
- [sensitivity_graph_plan.hpp](sensitivity_graph_plan.hpp) — Map the nodes needed for each requested derivative.
- [central_requirement.hpp](central_requirement.hpp) — Decide which scenarios require the central valuation.
- [reconstruction.cuh](reconstruction.cuh) · [result.cuh](result.cuh) — Combine node values into derivatives and store the results.
