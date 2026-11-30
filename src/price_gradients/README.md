# Prices and sensitivities

A gradient names the input and the unit in which it changes. For example, a strike quoted as a ratio has a derivative per unit of that ratio. For a spot-relative strike, a spot bump holds the resolved strike of the central contract fixed. A range accrual instead compares normalized performance with fixed ratio bounds. A derivative with respect to a maturity coordinate describes the recipe’s time perturbation.

The recipe lists the published coordinates. Use an analytical derivative or an identity when available. Otherwise a stencil combines prices at bumped parameters. Its rule specifies an absolute or relative step and the permitted direction near a boundary. Structurally inactive coordinates can be omitted.

For simulated prices, [common random numbers](../monte_carlo/price_gradients/README.md) couple the scenarios. For early exercise the [replay convention](../longstaff_schwartz/price_gradients/README.md) also specifies what happens to the exercise decision.

## In this folder

### Parameter selection and row mapping

- [configuration.hpp](configuration.hpp) · [stencil.hpp](stencil.hpp) — Select the parameters to bump and define finite-difference nodes.
- [product_parameter_access.cuh](product_parameter_access.cuh) — Device-safe access to a small compile-time list of float product members.
- [row_mapping.cuh](row_mapping.cuh) — Canonical model/product lookup for aligned and Cartesian price rows.
- [sensitivity_pair.hpp](sensitivity_pair.hpp) — Canonical pair of selected sensitivity coordinates.
- [sensitivity_parameter.cuh](sensitivity_parameter.cuh) — Compact ownership and index of one host-resolved sensitivity parameter.
- [sensitivity_request.hpp](sensitivity_request.hpp) — Derivative orders and host selection of requested sensitivity outputs.
- [time_configuration.hpp](time_configuration.hpp) — Calendar representation shared by gradient recipes and equity scenario plans.

### Finite differences and reconstruction

- [sensitivity_graph_plan.hpp](sensitivity_graph_plan.hpp) — Map the nodes needed for each requested derivative.
- [central_requirement.hpp](central_requirement.hpp) — Decide which scenarios require the central valuation.
- [reconstruction.cuh](reconstruction.cuh) · [result.cuh](result.cuh) — Combine node values into derivatives and store the results.
- [sensitivity_outputs.cuh](sensitivity_outputs.cuh) — Caller-owned price, gradient and diagonal-Hessian buffers.
- [sensitivity_stencil.cuh](sensitivity_stencil.cuh) — Represented finite-difference nodes and coefficients for one sensitivity.
- [sensitivity_task.cuh](sensitivity_task.cuh) — Row-local nodes and central-path requirement for one selected coordinate.

### Mixed second derivatives

- [mixed_sensitivity_outputs.cuh](mixed_sensitivity_outputs.cuh) — Caller-owned buffers for selected mixed second derivatives.
- [mixed_sensitivity_preparation.cuh](mixed_sensitivity_preparation.cuh) — Engine-neutral preparation of axial and corner finite-difference nodes.
- [mixed_sensitivity_reconstruction.cuh](mixed_sensitivity_reconstruction.cuh) — Shared pathwise reconstruction of one mixed second derivative.
- [mixed_sensitivity_stencil.cuh](mixed_sensitivity_stencil.cuh) — Tensor-product stencil for one selected mixed second derivative.
- [mixed_sensitivity_stencil_outputs.cuh](mixed_sensitivity_stencil_outputs.cuh) — Device output view for the row-local stencils used by mixed derivatives.

### Execution and device memory

- [device_preparation.cuh](device_preparation.cuh) — Generic finite-difference task preparation over a scenario adapter.
- [device_prepared_launch.cuh](device_prepared_launch.cuh) — Host-visible buffers and launch metadata for device-prepared sensitivities.
- [device_prepared_plan.hpp](device_prepared_plan.hpp) — Compact host plan for row-local sensitivity tasks built on the GPU.
- [device_prepared_stencil_launcher.cuh](device_prepared_stencil_launcher.cuh) — Shared host launcher for represented stencils built from compact inputs.
- [device_prepared_validation.hpp](device_prepared_validation.hpp) — Shared host validation for compact device-prepared sensitivity launches.
- [device_sensitivity_graph.cuh](device_sensitivity_graph.cuh) — Upload a host sensitivity graph into preallocated device storage.
- [execution_geometry.hpp](execution_geometry.hpp) — Work-count arithmetic shared by compact sensitivity kernels and planners.
- [launch.cuh](launch.cuh) — Caller-owned gradient outputs and common launch metadata.
- [sensitivity_strategy.hpp](sensitivity_strategy.hpp) — Execution strategy for finite-difference Monte Carlo sensitivities.
