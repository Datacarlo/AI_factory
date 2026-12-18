# Price sensitivity tests

Checks that sensitivity plans, bumped valuations and published derivatives agree across numerical engines.

## In this folder

### Test utilities and dataset conventions

- [american_cuda_test_support.cuh](american_cuda_test_support.cuh) — Shared execution and parity checks for device-prepared American sensitivities.
- [closed_form_mixed_cuda_test_support.cuh](closed_form_mixed_cuda_test_support.cuh) — Shared public-API fixture for selected mixed closed-form derivatives.
- [configuration_test.cpp](configuration_test.cpp) — Independent polynomial, domain, selection and Brownian covariance checks for host plans.
- [cuda_test_support.cuh](cuda_test_support.cuh) — Shared public-API fixtures for selected-gradient CUDA contract tests.
- [dataset_test.cpp](dataset_test.cpp) — Native gradient artifact checks include one-sided stencils and fail-before-write behavior.
- [diagonal_cuda_test_support.cuh](diagonal_cuda_test_support.cuh) — Shared public-API fixture for terminal diagonal-sensitivity CUDA tests.
- [diagonal_dataset_cuda_test.cpp](diagonal_dataset_cuda_test.cpp) — A short native campaign verifies diagonal rows and checkpoint replay.
- [launch_plan_test.cpp](launch_plan_test.cpp) — Planner/native work arithmetic: compact tasks, empty selection, caps and overflow.
- [mixed_node_graph_cuda_test_support.cuh](mixed_node_graph_cuda_test_support.cuh) — Shared public-API fixture for selected mixed-Hessian CUDA tests.
- [mixed_sensitivity_contract_test.cpp](mixed_sensitivity_contract_test.cpp) — Verify mixed sensitivity stencil reconstruction and graph contracts.
- [parameter_domain_test.cpp](parameter_domain_test.cpp) — Verify loaders and gradient policies share each model/product parameter domain.
- [test_artifact_contract.py](test_artifact_contract.py) — Small content checks for compact price and sensitivity datasets.

### Early exercise

- [carry_replay_cuda_test.cu](carry_replay_cuda_test.cu) — Check rate and dividend bumps at each frozen exercise date, including a short first interval.
- [american_cuda_test.cu](american_cuda_test.cu) — Check central prices and spot deltas when replaying Heston American exercise decisions.
- [bates_american_kernel_cuda_test.cu](bates_american_kernel_cuda_test.cu) — Bates American sensitivities: frozen-policy replay and jump-event coupling.
- [bermudan_swaption_cuda_test.cu](bermudan_swaption_cuda_test.cu) — Frozen-policy Bermudan sensitivities across fixed-income pricing paths.
- [exact_transition_american_kernel_cuda_test.cu](exact_transition_american_kernel_cuda_test.cu) — Exact-transition American gradients share one frozen-exercise contract.
- [fixed_step_american_cuda_test.cu](fixed_step_american_cuda_test.cu) — Fixed-step American gradients share the same device-prepared LSM contract.
- [sabr_heston32_american_kernel_cuda_test.cu](sabr_heston32_american_kernel_cuda_test.cu) — American compositions: state normalization, CRN replay, contracts and row mapping.

### Interest rates

- [bond_barrier_first_cuda_test.cpp](bond_barrier_first_cuda_test.cpp) — First-order CRN checks for a grid-monitored zero-coupon bond barrier call.
- [cir_european_swaption_kernel_cuda_test.cu](cir_european_swaption_kernel_cuda_test.cu) — CIR Jamshidian sensitivities: compact preparation, scalar/cooperative parity.
- [fixed_income_terminal_node_graph_cuda_test.cpp](fixed_income_terminal_node_graph_cuda_test.cpp) — Fixed-income terminal MC bindings: mono and node-graph bitwise parity.
- [flat_fixed_income_cuda_test.cu](flat_fixed_income_cuda_test.cu) — Flat fitted scalar bindings: rows sharing warps match isolated launches.

### Rough volatility

- [log_bergomi_estimators_cuda_test.cu](log_bergomi_estimators_cuda_test.cu) — Carry at each observation, conditional Black–Scholes limit and weighted forward.
- [rough_gaussian_node_graph_cuda_test.cu](rough_gaussian_node_graph_cuda_test.cu) — Gaussian rough FFT graph: shared spectra, CRN and central pricing parity.
- [rough_gaussian_path_node_graph_cuda_test.cu](rough_gaussian_path_node_graph_cuda_test.cu) — Gaussian rough Asian graph: cached FFT, path payoff, CRN and price parity.
- [rough_lift_node_graph_cuda_test.cu](rough_lift_node_graph_cuda_test.cu) — RH and QRH graph: CRN, Cartesian reuse, first/diagonal orders and price parity.
- [rough_lift_path_node_graph_cuda_test.cu](rough_lift_path_node_graph_cuda_test.cu) — Asian path graph must preserve the existing prepared-lift price and CRN moments.
- [rough_path_schedule_node_graph_kernel_cuda_test.cu](rough_path_schedule_node_graph_kernel_cuda_test.cu) — Exercise dense barrier, discrete reset, and regular-observation rough graphs.
- [rough_terminal_product_node_graph_cuda_test.cu](rough_terminal_product_node_graph_cuda_test.cu) — Non-European terminal product exercises the shared rough graph payoff policy.

### Scenario graphs and shared work

- [central_work_cuda_test.cu](central_work_cuda_test.cu) — Count the work performed by the compact (row, sensitivity) terminal kernel.
- [mixed_path_node_graph_cuda_test.cu](mixed_path_node_graph_cuda_test.cu) — Full-Hessian path bindings preserve existing price and diagonal results.
- [mixed_terminal_node_graph_cuda_test.cu](mixed_terminal_node_graph_cuda_test.cu) — Full-Hessian Heston pilot for the selected terminal node graph.
- [path_node_graph_cuda_test.cu](path_node_graph_cuda_test.cu) — Public path-product bindings: mono and node-graph sensitivities are bitwise equal.
- [terminal_binding_matrix_cuda_test.cpp](terminal_binding_matrix_cuda_test.cpp) — Public binding matrix: mono and node-graph terminal sensitivities are bitwise equal.
- [terminal_node_graph_cuda_test.cu](terminal_node_graph_cuda_test.cu) — Bitwise parity of the terminal three-kernel graph against the mono engine.

### Equity dynamics and terminal payoffs

- [bates_kernel_cuda_test.cu](bates_kernel_cuda_test.cu) — Bates terminal aggregation, event coupling and diagonal sensitivities.
- [cev_cuda_test.cu](cev_cuda_test.cu) — Nonhomogeneous paths, absorbing CEV states, boundaries and legacy delta parity.
- [diffusion_models_cuda_test.cu](diffusion_models_cuda_test.cu) — Compact-gradient coverage for the remaining finite-step equity diffusions.
- [european_cuda_test.cu](european_cuda_test.cu) — Public selected-gradient checks: historical parity, analytic Greeks, subsets and launch guards.
- [kou_kernel_cuda_test.cu](kou_kernel_cuda_test.cu) — Kou event replay, analytical prices and selected diagonal sensitivities.
- [levy_kernel_cuda_test.cu](levy_kernel_cuda_test.cu) — Exact Variance-Gamma and NIG terminal gradients over shared primitives.
- [merton_kernel_cuda_test.cu](merton_kernel_cuda_test.cu) — Fixed-horizon Merton CRN coupling and spot-delta compatibility within the current RNG mapping.
- [sabr_cuda_test.cu](sabr_cuda_test.cu) — SABR terminal sensitivities reuse the canonical transition and Philox path.
- [terminal_products_cuda_test.cu](terminal_products_cuda_test.cu) — Generic terminal-product sensitivities over step and exact MC engines.
