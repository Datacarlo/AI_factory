// Validate complete sensitivity rows before staging native JSON/YAML artifacts.
#include "tools/datasets/price_gradients/dataset.hpp"
#include "tools/datasets/artifact_io.hpp"
#include "tools/datasets/single_asset_json.hpp"
#include "pricing_rows/result_index.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace ai_factory::workbench::datasets::price_gradients {
namespace lspg = ::ai_factory::workbench::longstaff_schwartz::price_gradients;
namespace pg = ::ai_factory::workbench::price_gradients;

namespace {

pg::SensitivityRequest effective_request(const Recipe& recipe) {
    return recipe.sensitivity_request.value_or(
        pg::SensitivityRequest{recipe.orders}
    );
}

pg::SensitivityGraphPlan effective_graph(const Recipe& recipe) {
    return pg::make_sensitivity_graph_plan(
        effective_request(recipe),
        recipe.configuration.sensitivities.size()
    );
}

bool same_graph(
    const pg::SensitivityGraphPlan& first,
    const pg::SensitivityGraphPlan& second
) {
    return first.first == second.first
        && first.diagonal_second == second.diagonal_second
        && first.mixed_second == second.mixed_second
        && first.coordinate_uses == second.coordinate_uses
        && first.node_capacity == second.node_capacity;
}

std::string mixed_name(
    const Recipe& recipe,
    pg::SensitivityPair pair
) {
    return recipe.configuration.sensitivities[pair.first].parameter + "|"
        + recipe.configuration.sensitivities[pair.second].parameter;
}

std::pair<double, double> reconstruct_from_price(
    const ReconstructibleSensitivity& sensitivity,
    const nlohmann::ordered_json& model,
    const nlohmann::ordered_json& product,
    double price,
    double standard_error
) {
    const auto positive_parameter = [](const nlohmann::ordered_json& row,
                                       const char* name) {
        const double value = row.at("parameters").at(name).get<double>();
        if (!std::isfinite(value) || !(value > 0.0)) {
            throw std::invalid_argument(
                std::string("Invalid analytic gradient denominator: ") + name
            );
        }
        return value;
    };
    double value = 0.0;
    double error = 0.0;
    if (sensitivity.parameter == "product.cash_payoff"
        && sensitivity.formula == "price / product.cash_payoff"
        && sensitivity.standard_error
            == "standard_error / product.cash_payoff") {
        const double cash = positive_parameter(product, "cash_payoff");
        value = price / cash;
        error = standard_error / cash;
    } else if (sensitivity.parameter == "product.coupon_rate"
        && sensitivity.formula
            == "(price - exp(-model.risk_free_rate * product.maturity / 252)) / product.coupon_rate"
        && sensitivity.standard_error
            == "standard_error / product.coupon_rate") {
        const double coupon = positive_parameter(product, "coupon_rate");
        const double rate = model.at("parameters").at("risk_free_rate").get<double>();
        const double maturity = product.at("parameters").at("maturity").get<double>();
        value = (price - std::exp(-rate * maturity / 252.0)) / coupon;
        error = standard_error / coupon;
    } else if (sensitivity.parameter == "model.spot"
        && sensitivity.formula == "price / model.spot"
        && sensitivity.standard_error == "standard_error / model.spot") {
        const double spot = positive_parameter(model, "spot");
        value = price / spot;
        error = standard_error / spot;
    } else {
        throw std::invalid_argument("Unknown analytic gradient formula.");
    }
    if (!std::isfinite(value) || !std::isfinite(error) || error < 0.0) {
        throw std::invalid_argument("Non-finite analytic gradient output.");
    }
    return {value, error};
}

std::size_t checked_product(
    std::size_t first,
    std::size_t second,
    const char* label
) {
    if (first != 0U
        && second > std::numeric_limits<std::size_t>::max() / first) {
        throw std::overflow_error(label);
    }
    return first * second;
}

}  // namespace

void require_product_quote_convention(const Recipe& recipe) {
    if (!recipe.product_quote_mode.has_value()) return;
    const auto product = read_json_file(recipe.product_input);
    if (!product.contains("quote_convention")
        || !product.at("quote_convention").contains("strike")
        || product.at("quote_convention").at("strike").value(
            "mode", std::string{}) != *recipe.product_quote_mode) {
        throw std::invalid_argument(
            "Product dataset quote convention differs from compiled generator."
        );
    }
}

void append_exercise_replay_metadata(
    const Recipe& recipe,
    nlohmann::ordered_json& metadata
) {
    if (recipe.exercise_replay.has_value()) {
        metadata["exercise_replay"] = lspg::to_string(*recipe.exercise_replay);
    }
}

nlohmann::ordered_json sensitivity_metadata(
    const Recipe& recipe,
    bool stochastic
) {
    const auto graph = effective_graph(recipe);
    auto selections = nlohmann::ordered_json::array();
    for (const auto& selection : recipe.configuration.sensitivities) {
        selections.push_back({
            {"parameter", selection.parameter},
            {"displacement", selection.bump.displacement},
            {"scale", selection.bump.scale == pg::BumpScale::absolute
                ? "absolute" : "relative"},
            {"boundary", selection.bump.boundary
                == pg::BoundaryRule::central_only
                    ? "central_only"
                    : "central_then_one_sided_order2"},
        });
    }
    nlohmann::ordered_json metadata{
        {"method", stochastic
            ? "finite_difference_shared_innovations"
            : "finite_difference"},
        {"parameters", selections},
    };
    if (!recipe.reconstructible_sensitivities.empty()) {
        auto reconstructed = nlohmann::ordered_json::array();
        for (const auto& item : recipe.reconstructible_sensitivities) {
            reconstructed.push_back({
                {"parameter", item.parameter},
                {"formula", item.formula},
                {"standard_error", item.standard_error},
            });
        }
        metadata["reconstructible_from_price"] = std::move(reconstructed);
    }
    auto orders = nlohmann::ordered_json::array();
    if (!graph.first.empty()) orders.push_back("first");
    if (!graph.diagonal_second.empty()) orders.push_back("diagonal_second");
    if (!graph.mixed_second.empty()) orders.push_back("mixed_second");
    if (orders != nlohmann::ordered_json::array({"first"})
        || recipe.sensitivity_request.has_value()) {
        metadata["orders"] = std::move(orders);
    }
    const auto request = effective_request(recipe);
    if (request.has_selected_outputs()) {
        const auto selected_names = [&](const auto& coordinates) {
            auto result = nlohmann::ordered_json::array();
            for (const auto coordinate : coordinates) {
                result.push_back(
                    recipe.configuration.sensitivities[
                        coordinate
                    ].parameter
                );
            }
            return result;
        };
        if (!graph.first.empty()) {
            metadata["first"] = selected_names(graph.first);
        }
        if (!graph.diagonal_second.empty()) {
            metadata["diagonal_second"] =
                selected_names(graph.diagonal_second);
        }
    }
    if (!graph.mixed_second.empty()) {
        if (request.all_mixed_second && !request.has_selected_outputs()) {
            metadata["mixed_second"] = "all";
        } else {
            auto pairs = nlohmann::ordered_json::array();
            for (const auto pair : graph.mixed_second) {
                pairs.push_back({
                    {"first", recipe.configuration.sensitivities[
                        pair.first
                    ].parameter},
                    {"second", recipe.configuration.sensitivities[
                        pair.second
                    ].parameter},
                });
            }
            metadata["mixed_second"] = std::move(pairs);
        }
    }
    return metadata;
}

void write_dataset(const Recipe& recipe, const Results& result) {
    recipe.configuration.validate(recipe.configuration.sensitivities.size());
    recipe.time.validate();

    const double reciprocal_dt = 1.0 / recipe.time.dt;
    if (reciprocal_dt < 1.0
        || reciprocal_dt > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument(
            "Gradient artifact requires an integer steps-per-year grid."
        );
    }
    const auto steps_per_year =
        static_cast<std::uint32_t>(std::llround(reciprocal_dt));
    if (1.0f / static_cast<float>(steps_per_year) != recipe.time.dt) {
        throw std::invalid_argument(
            "Gradient artifact dt is not a reciprocal integer grid."
        );
    }

    const auto models = read_json_file(recipe.model_input);
    const auto products = read_json_file(recipe.product_input);
    nlohmann::ordered_json curves;
    const nlohmann::ordered_json* curve_rows = nullptr;
    if (!recipe.curve_input.empty()) {
        curves = read_json_file(recipe.curve_input);
        curve_rows = &curves.at("curves");
    }
    const auto& model_rows = models.at("models");
    const auto& product_rows = products.at("products");
    const auto candidate_count = curve_rows == nullptr
        ? price_row_count(
            model_rows.size(), product_rows.size(), recipe.construction
        )
        : price_row_count(
            model_rows.size(),
            curve_rows->size(),
            product_rows.size(),
            recipe.construction
        );

    const auto count = result.candidate_rows.empty()
        ? candidate_count : result.candidate_rows.size();
    if (!result.candidate_rows.empty()) {
        if (result.candidate_rows.size() >= candidate_count)
            throw std::invalid_argument("Noncompact candidate row map.");
        std::uint32_t previous = 0U;
        bool first = true;
        for (const auto candidate : result.candidate_rows) {
            if (candidate >= candidate_count || (!first && candidate <= previous))
                throw std::invalid_argument("Candidate row map is not ordered.");
            previous = candidate;
            first = false;
        }
    }

    const auto sensitivity_count =
        recipe.configuration.sensitivities.size();
    const auto graph = effective_graph(recipe);
    if (!result.sensitivity_graph.coordinate_uses.empty()
        && !same_graph(graph, result.sensitivity_graph)) {
        throw std::invalid_argument(
            "Gradient artifact graph differs from its recipe."
        );
    }
    const auto first_count = graph.first.size();
    const auto diagonal_count = graph.diagonal_second.size();
    const auto mixed_count = graph.mixed_second.size();
    if (recipe.price_only_output && sensitivity_count != 0U) {
        throw std::invalid_argument(
            "Price-only generation must not request sensitivities."
        );
    }
    if (graph.output_count() == 1U && !recipe.price_only_output) {
        throw std::invalid_argument(
            "Gradient artifact has no requested sensitivity output."
        );
    }

    const auto axis_stencil_count = checked_product(
        count, sensitivity_count, "Gradient stencil cardinality overflow."
    );
    const auto first_output_count = checked_product(
        count, first_count, "Gradient output cardinality overflow."
    );
    const auto diagonal_output_count = checked_product(
        count, diagonal_count, "Diagonal output cardinality overflow."
    );
    const auto mixed_output_count = checked_product(
        count, mixed_count, "Mixed output cardinality overflow."
    );
    const bool stochastic =
        result.execution.at("paths_per_price").get<std::size_t>() != 0U;
    const auto& scenario_count = result.execution.at("scenario_count");
    const bool scenario_shape_valid = scenario_count.is_null()
        ? result.execution.value("materialized_scenario_count", 1U) == 0U
        : scenario_count.get<std::size_t>()
            == 1U + 2U * sensitivity_count;

    if (result.prices.size() != count
        || result.gradients.size() != first_output_count
        || result.stencils.size() != axis_stencil_count
        || result.diagonal_hessians.size() != diagonal_output_count
        || result.diagonal_stencils.size()
            != (diagonal_count == 0U ? 0U : axis_stencil_count)
        || result.mixed_hessians.size() != mixed_output_count
        || result.mixed_stencils.size() != mixed_output_count
        || result.price_errors.size() != (stochastic ? count : 0U)
        || result.gradient_errors.size()
            != (stochastic ? first_output_count : 0U)
        || result.diagonal_hessian_errors.size()
            != (stochastic ? diagonal_output_count : 0U)
        || result.mixed_hessian_errors.size()
            != (stochastic ? mixed_output_count : 0U)
        || result.execution.at("sensitivity_count").get<std::size_t>()
            != sensitivity_count
        || !scenario_shape_valid) {
        throw std::invalid_argument(
            "Incomplete price-gradient outputs or inconsistent execution shape."
        );
    }

    const auto require_finite = [&](const std::vector<float>& values,
                                    const char* field, std::size_t width) {
        for (std::size_t index = 0U; index < values.size(); ++index) {
            if (!std::isfinite(values[index])) {
                throw std::invalid_argument(
                    "Non-finite gradient artifact value in "
                    + std::string(field) + " at row "
                    + std::to_string(index / width) + ", column "
                    + std::to_string(index % width) + "."
                );
            }
        }
    };
    require_finite(result.prices, "prices", 1U);
    require_finite(result.gradients, "gradients", std::max(first_count, std::size_t{1}));
    require_finite(result.price_errors, "price_errors", 1U);
    require_finite(result.gradient_errors, "gradient_errors", std::max(first_count, std::size_t{1}));
    require_finite(result.diagonal_hessians, "diagonal_hessians", std::max(diagonal_count, std::size_t{1}));
    require_finite(result.diagonal_hessian_errors, "diagonal_hessian_errors", std::max(diagonal_count, std::size_t{1}));
    require_finite(result.mixed_hessians, "mixed_hessians", std::max(mixed_count, std::size_t{1}));
    require_finite(result.mixed_hessian_errors, "mixed_hessian_errors", std::max(mixed_count, std::size_t{1}));
    for (const auto* errors : {
             &result.price_errors,
             &result.gradient_errors,
             &result.diagonal_hessian_errors,
             &result.mixed_hessian_errors,
         }) {
        for (const float error : *errors) {
            if (error < 0.0f) {
                throw std::invalid_argument(
                    "Negative gradient sampling error."
                );
            }
        }
    }
    if (!std::isfinite(result.wall_seconds)
        || !std::isfinite(result.kernel_seconds)
        || result.wall_seconds < 0.0
        || result.kernel_seconds < 0.0) {
        throw std::invalid_argument("Invalid gradient execution timing.");
    }

    // Keep identity and input references beside the data. Bump rules remain
    // in the recipe; measured execution and hardware belong to the receipt.
    const auto dataset_reference = [](const nlohmann::ordered_json& input) {
        return nlohmann::ordered_json{
            {"id", input.at("database_id")},
        };
    };
    nlohmann::ordered_json document = {
        {"database_id", recipe.dataset.stem().string()},
        {"model_family", models.at("model_family")},
        {"product_family", products.at("product_family")},
    };
    if (curve_rows != nullptr) {
        document["curve_family"] = curves.at("curve_family");
    }
    if (recipe.option_side.has_value()) {
        const auto& side = *recipe.option_side;
        if (side != "call" && side != "put"
            && side != "payer" && side != "receiver") {
            throw std::invalid_argument("Unknown priced option side.");
        }
        document["option_side"] = side;
    }
    document["row_count"] = count;
    document["model_dataset"] = dataset_reference(models);
    document["product_dataset"] = dataset_reference(products);
    if (curve_rows != nullptr) {
        document["curve_dataset"] = dataset_reference(curves);
    }
    if (products.contains("time_convention")) {
        document["time_convention"] = products.at("time_convention");
    }
    if (products.contains("quote_convention")) {
        document["quote_convention"] = products.at("quote_convention");
    }
    write_single_asset_json(recipe.dataset, document, count, [&](std::size_t row) {
        auto gradients = nlohmann::ordered_json::object();
        auto diagonal_hessians = nlohmann::ordered_json::object();
        auto mixed_hessians = nlohmann::ordered_json::object();
        auto gradient_errors = nlohmann::ordered_json::object();
        auto diagonal_errors = nlohmann::ordered_json::object();
        auto mixed_errors = nlohmann::ordered_json::object();

        for (std::size_t coordinate = 0U;
             coordinate < sensitivity_count;
             ++coordinate) {
            if (graph.coordinate_uses[coordinate]
                == pg::SensitivityCoordinateUse::none) {
                continue;
            }
            const auto& name =
                recipe.configuration.sensitivities[coordinate].parameter;
            const auto& stencil =
                result.stencils[row * sensitivity_count + coordinate];
            const float execution_width = stencil.second - stencil.first;
            if (!std::isfinite(stencil.central)
                || !std::isfinite(stencil.first)
                || !std::isfinite(stencil.second)
                || !std::isfinite(stencil.displacement)
                || !(stencil.displacement > 0.0f)
                || !std::isfinite(stencil.first_weight)
                || !std::isfinite(stencil.second_weight)
                || !std::isfinite(stencil.represented_width)
                || stencil.represented_width == 0.0f
                || !std::isfinite(execution_width)
                || execution_width == 0.0f) {
                throw std::invalid_argument(
                    "Invalid represented gradient stencil."
                );
            }
            // Spot-relative equity product quotes have absolute execution
            // nodes but finite-difference weights in quoted ratio units.
            const bool quoted_level =
                stencil.represented_width != execution_width;
            if (quoted_level && name.rfind("product.", 0U) != 0U) {
                throw std::invalid_argument(
                    "A non-product stencil mixes coordinate units."
                );
            }
            const double coordinate_scale = quoted_level
                ? static_cast<double>(execution_width)
                    / stencil.represented_width
                : 1.0;
            // Keep the represented endpoints in double. Rounding each
            // absolute FP32 node back to FP32 quote units can erase a small
            // bump when the central quote is much larger than its width.
            const auto quote_node = [coordinate_scale](float value) {
                return static_cast<double>(value) / coordinate_scale;
            };
            const double central = quote_node(stencil.central);
            const double first = quote_node(stencil.first);
            const double second = quote_node(stencil.second);
            const double represented_width = second - first;
            if (!std::isfinite(coordinate_scale)
                || !(coordinate_scale > 0.0)
                || !std::isfinite(central)
                || !std::isfinite(first)
                || !std::isfinite(second)
                || represented_width == 0.0f
                || std::abs(static_cast<double>(represented_width)
                        - stencil.represented_width)
                    > 2e-5 * std::abs(stencil.represented_width)) {
                throw std::invalid_argument(
                    "Represented quote endpoints disagree with gradient weights."
                );
            }
            const bool centered =
                stencil.kind == pg::StencilKind::centered;
            const bool forward =
                stencil.kind == pg::StencilKind::forward;
            const bool backward =
                stencil.kind == pg::StencilKind::backward;
            if (!(centered
                    && stencil.first < stencil.central
                    && stencil.central < stencil.second)
                && !(forward
                    && stencil.central < stencil.first
                    && stencil.first < stencil.second)
                && !(backward
                    && stencil.second < stencil.first
                    && stencil.first < stencil.central)) {
                throw std::invalid_argument(
                    "Stencil orientation disagrees with its endpoints."
                );
            }
            const auto& bump =
                recipe.configuration.sensitivities[coordinate].bump;
            const float requested = bump.scale == pg::BumpScale::relative
                ? static_cast<float>(bump.displacement)
                    * std::abs(static_cast<float>(central))
                : static_cast<float>(bump.displacement);
            if (!(requested > 0.0f)
                || std::abs(stencil.displacement - requested)
                    > 2e-4f * requested
                || (bump.boundary == pg::BoundaryRule::central_only
                    && !centered)) {
                throw std::invalid_argument(
                    "Gradient stencil contradicts its recipe bump rule."
                );
            }

            if (pg::has_coordinate_use(
                    graph.coordinate_uses[coordinate],
                    pg::SensitivityCoordinateUse::diagonal_second
                )) {
                const auto& diagonal =
                    result.diagonal_stencils[
                        row * sensitivity_count + coordinate
                    ];
                if (diagonal.node_count < 3U
                    || diagonal.node_count > 4U
                    || diagonal.parameter_values[0U] != stencil.central
                    || diagonal.parameter_values[1U] != stencil.first
                    || diagonal.parameter_values[2U] != stencil.second
                    || diagonal.kind != stencil.kind
                    || diagonal.displacement != stencil.displacement
                    || diagonal.represented_width
                        != stencil.represented_width) {
                    throw std::invalid_argument(
                        "Diagonal stencil disagrees with its first-order nodes."
                    );
                }
                for (unsigned int node = 0U;
                     node < diagonal.node_count;
                     ++node) {
                    if (!std::isfinite(diagonal.parameter_values[node])
                        || !std::isfinite(diagonal.second_weights[node])) {
                        throw std::invalid_argument(
                            "Non-finite diagonal stencil node or weight."
                        );
                    }
                }
            }
        }

        for (std::size_t selected = 0U;
             selected < first_count;
             ++selected) {
            const auto& name = recipe.configuration.sensitivities[
                graph.first[selected]
            ].parameter;
            gradients[name] = result.gradients[
                row * first_count + selected
            ];
            if (stochastic) {
                gradient_errors[name] = result.gradient_errors[
                    row * first_count + selected
                ];
            }
        }
        for (std::size_t selected = 0U;
             selected < diagonal_count;
             ++selected) {
            const auto& name = recipe.configuration.sensitivities[
                graph.diagonal_second[selected]
            ].parameter;
            diagonal_hessians[name] = result.diagonal_hessians[
                row * diagonal_count + selected
            ];
            if (stochastic) {
                diagonal_errors[name] =
                    result.diagonal_hessian_errors[
                        row * diagonal_count + selected
                    ];
            }
        }
        for (std::size_t selected = 0U;
             selected < mixed_count;
             ++selected) {
            const auto label = mixed_name(
                recipe, graph.mixed_second[selected]
            );
            mixed_hessians[label] = result.mixed_hessians[
                row * mixed_count + selected
            ];
            if (stochastic) {
                mixed_errors[label] = result.mixed_hessian_errors[
                    row * mixed_count + selected
                ];
            }
            const auto& stencil =
                result.mixed_stencils[row * mixed_count + selected];
            if (stencil.node_count == 0U
                || stencil.node_count > pg::kMixedSensitivityNodeCapacity) {
                throw std::invalid_argument(
                    "Invalid mixed sensitivity stencil cardinality."
                );
            }
            for (unsigned int node = 0U;
                 node < stencil.node_count;
                 ++node) {
                if (!std::isfinite(stencil.weights[node])
                    || stencil.first_local_nodes[node] > 2U
                    || stencil.second_local_nodes[node] > 2U) {
                    throw std::invalid_argument(
                        "Invalid mixed sensitivity stencil support."
                    );
                }
            }
        }

        nlohmann::ordered_json output_row;
        const nlohmann::ordered_json* model_parameters = nullptr;
        const nlohmann::ordered_json* product_parameters = nullptr;
        if (curve_rows == nullptr) {
            const auto indices = decode_model_product_result_index(
                result.candidate_rows.empty() ? row : result.candidate_rows[row],
                product_rows.size(), recipe.construction
            );
            const auto& model_row = model_rows.at(indices.model_index);
            const auto& product_row = product_rows.at(indices.product_index);
            model_parameters = &model_row;
            product_parameters = &product_row;
            output_row = single_asset_observation(row, model_row, product_row);
        } else {
            const auto indices = decode_model_curve_product_result_index(
                result.candidate_rows.empty() ? row : result.candidate_rows[row],
                curve_rows->size(),
                product_rows.size(),
                recipe.construction
            );
            const auto& model_row = model_rows.at(indices.model_index);
            const auto& product_row = product_rows.at(indices.product_index);
            model_parameters = &model_row;
            product_parameters = &product_row;
            output_row = single_asset_observation(row, model_row, product_row,
                &curve_rows->at(indices.curve_index));
        }
        output_row["price"] = result.prices[row];
        for (const auto& item : recipe.reconstructible_sensitivities) {
            if (gradients.contains(item.parameter)) {
                throw std::invalid_argument(
                    "Analytic gradient duplicates a bumped coordinate."
                );
            }
            const auto [value, error] = reconstruct_from_price(
                item, *model_parameters, *product_parameters,
                result.prices[row],
                stochastic ? result.price_errors[row] : 0.0
            );
            gradients[item.parameter] = value;
            if (stochastic) gradient_errors[item.parameter] = error;
        }
        if (first_count != 0U || !recipe.reconstructible_sensitivities.empty()) {
            output_row["gradients"] = gradients;
        }
        if (diagonal_count != 0U) {
            output_row["diagonal_hessians"] = diagonal_hessians;
        }
        if (mixed_count != 0U) {
            output_row["mixed_hessians"] = mixed_hessians;
        }
        if (stochastic) {
            output_row["standard_error"] = result.price_errors[row];
            if (first_count != 0U
                || !recipe.reconstructible_sensitivities.empty()) {
                output_row["gradient_standard_errors"] = gradient_errors;
            }
            if (diagonal_count != 0U) {
                output_row["diagonal_hessian_standard_errors"] =
                    diagonal_errors;
            }
            if (mixed_count != 0U) {
                output_row["mixed_hessian_standard_errors"] = mixed_errors;
            }
        }
        if (recipe.price_only_output) {
            output_row.erase("gradients");
            output_row.erase("gradient_standard_errors");
            output_row.erase("diagonal_hessians");
            output_row.erase("diagonal_hessian_standard_errors");
            output_row.erase("mixed_hessians");
            output_row.erase("mixed_hessian_standard_errors");
        }
        return output_row;
    }, recipe.shortest_json_decimals);

    nlohmann::ordered_json receipt_execution = result.execution;
    receipt_execution["paths_per_price"] = result.execution.value(
        "paths_per_price",
        result.execution.value("monte_carlo_paths_per_price", 0U)
    );
    write_generation_receipt(
        recipe.catalog,
        count,
        receipt_execution,
        result.wall_seconds,
        result.kernel_seconds
    );
}

}  // namespace ai_factory::workbench::datasets::price_gradients
