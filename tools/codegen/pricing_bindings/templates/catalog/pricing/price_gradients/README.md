# Catalog · Pricing · price sensitivities templates

These templates produce catalogue entry points. They select the inputs and call the shared generation routines for the indicated pricing or sampling method.

## In this folder

Each cell links to a generator template for the indicated derivative order.

| Contract or engine | First derivatives | Diagonal second derivatives | Mixed second derivatives |
| --- | --- | --- |
| Markovian equity | [Template](generator.cpp.tpl) | — | [Template](equity_mixed_hessian_generator.cpp.tpl) |
| American option | [Template](american_option_generator.cpp.tpl) | [Template](american_option_diagonal_generator.cpp.tpl) | [Template](american_option_mixed_hessian_generator.cpp.tpl) |
| Bermudan swaption | [Template](fixed_income_bermudan_swaption_generator.cpp.tpl) | [Template](fixed_income_bermudan_swaption_diagonal_generator.cpp.tpl) | [Template](fixed_income_bermudan_swaption_mixed_hessian_generator.cpp.tpl) |
| European swaption | [Template](fixed_income_european_swaption_generator.cpp.tpl) | [Template](fixed_income_european_swaption_diagonal_generator.cpp.tpl) | [Template](fixed_income_european_swaption_mixed_hessian_generator.cpp.tpl) |
| European swaption, shared scenario graph | — | [Template](fixed_income_european_swaption_node_graph_diagonal_generator.cpp.tpl) | — |
| Bond barrier | [Template](fixed_income_bond_barrier_generator.cpp.tpl) | — | — |
| Scalar rate product | [Template](fixed_income_scalar_product_generator.cpp.tpl) | [Template](fixed_income_scalar_product_diagonal_generator.cpp.tpl) | [Template](fixed_income_scalar_product_mixed_hessian_generator.cpp.tpl) |
| Monte Carlo scenario graph | [Template](monte_carlo_node_graph_first_generator.cpp.tpl) | [Template](monte_carlo_node_graph_diagonal_generator.cpp.tpl) | — |
| Rough-model scenario graph | [Template](rough_node_graph_first_generator.cpp.tpl) | — | — |
| Terminal payoff | — | [Template](terminal_diagonal_generator.cpp.tpl) | — |
