# Equity price sensitivities

These launchers prepare equity model and contract bumps. They route each valuation to the terminal or path-dependent engine.

## Rate and dividend sensitivities

For Heston, Bates, rough Bergomi and rough Stein–Stein, the volatility path is independent of the rate and dividend yield.
For European options, digitals, asset-or-nothing options, gap options and straddles, the first-order engine reuses the central terminal spot.
It applies the change in drift once, using the same random draws for both sides of the bump.

$$
S_T(r+\Delta r,q+\Delta q)=S_T(r,q)\,e^{(\Delta r-\Delta q)T}.
$$

The same identity holds at each observation time $t$. On fine grids the engine shifts the spot when the contract observes it. This avoids accumulating small rounding errors at every simulation step. Each cash flow is discounted at its payment date using the scenario rate.

| First-order simulation | Where the shift applies |
| --- | --- |
| [Fixed-step paths](../../monte_carlo/price_gradients/path_sensitivity_policy.cuh) for Heston, Bates, Black–Scholes and Variance Gamma | Each fixing, including intermediate barrier and coupon observations |
| [Gaussian Volterra paths](../../volterra/price_gradients/gaussian_carry_path.cuh) for rough Bergomi, rough Stein–Stein and log-modulated rough Bergomi | Each observed log spot, using elapsed simulation time |
| [Frozen exercise](../../longstaff_schwartz/price_gradients/device_prepared_fixed_step_frozen_exercise_replay.cuh) for Heston and Bates | The stopping date selected on the central path |

This shift requires a multiplicative spot process whose stochastic factor is independent of carry. CEV and SABR need their own bumped dynamics. Closed forms and exact transitions keep their direct evaluation.

When both derivatives are requested, the first-order Monte Carlo engine can
share one simulation across the central contract and the four rate and yield
bumps. Each scenario keeps its own discount factors and contract state.
The [selector](../../monte_carlo/price_gradients/carry_pair.hpp) finds the
two parameters in any order. Requesting either derivative alone still works.

The diagonal Hessian engine evolves the bumped dynamics separately. Rounding
in the stepwise drift can therefore affect the first derivatives returned
alongside the Hessian.

## In this folder

- [device_preparation.cuh](device_preparation.cuh) — Prepare parameter values and apply the requested bump on the GPU.
- [device_prepared_plan.hpp](device_prepared_plan.hpp) — Equity compatibility names for the asset-agnostic compact host plan.
- [device_prepared_stencil_launcher.cuh](device_prepared_stencil_launcher.cuh) — Equity compatibility name for the generic represented-stencil launcher.
- [mixed_path_node_graph_launcher.cuh](mixed_path_node_graph_launcher.cuh) — Public host composition for path sensitivity graphs with mixed outputs.
- [mixed_terminal_node_graph_launcher.cuh](mixed_terminal_node_graph_launcher.cuh) — Public host composition for terminal sensitivity graphs with mixed outputs.
- [path_device_prepared_launcher.cuh](path_device_prepared_launcher.cuh) — Host composition for device-prepared path Monte Carlo sensitivities.
- [path_device_prepared_plan.hpp](path_device_prepared_plan.hpp) — Host plan for non-exercise path sensitivities built row-locally on the GPU.
- [path_node_graph_launcher.cuh](path_node_graph_launcher.cuh) — Shared host composition and workspace planning for path node graphs.
- [scenario_closed_form_policy.cuh](scenario_closed_form_policy.cuh) — Adapt an existing scalar closed-form policy to a prepared sensitivity scenario.
- [terminal_device_preparation.cuh](terminal_device_preparation.cuh) — Compose model and product adapters into a device-prepared terminal scenario.
- [terminal_device_prepared_launcher.cuh](terminal_device_prepared_launcher.cuh) — Shared host composition for device-prepared terminal Monte Carlo sensitivities.
- [terminal_device_prepared_plan.hpp](terminal_device_prepared_plan.hpp) — Host plan for terminal sensitivities whose row-local nodes are built on GPU.
- [terminal_node_graph_launcher.cuh](terminal_node_graph_launcher.cuh) — Shared host composition and bounded workspace planning for terminal node graphs.
- [terminal_product_sensitivity_policy.cuh](terminal_product_sensitivity_policy.cuh) — Add finite-difference contraction to an existing terminal product policy.
- [terminal_scenario.cuh](terminal_scenario.cuh) — Row-local terminal scenario built from a central model/product pair.
