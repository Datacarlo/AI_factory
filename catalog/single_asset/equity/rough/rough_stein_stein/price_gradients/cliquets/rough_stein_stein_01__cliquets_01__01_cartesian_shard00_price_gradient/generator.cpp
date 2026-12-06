// Generated rough_stein_stein cliquet first-order rough graph recipe.
#include "model/equity/rough/rough_stein_stein/product/cliquet_price_gradients.cuh"
#include "model/equity/rough/rough_stein_stein/product/cliquet.cuh"
#include "model/equity/rough/rough_stein_stein/dataset.hpp"
#include "product/cliquet/dataset.hpp"
#include "tools/pricing/price_gradients/rough_generation.cuh"

int main() {
    using namespace ai_factory::workbench;
    namespace pg = price_gradients;
    namespace binding = model::equity::rough_stein_stein;
    try {
        datasets::price_gradients::Recipe recipe{
            "datasets/parameters/model/equity/rough/rough_stein_stein/parameters/rough_stein_stein_01.json", "datasets/parameters/product/cliquet/cliquets_01_shard00.json", "datasets/single_asset/equity/rough/rough_stein_stein/price_gradients/cliquets/rough_stein_stein_01__cliquets_01__01_cartesian_shard00_price_gradient.json", "catalog/single_asset/equity/rough/rough_stein_stein/price_gradients/cliquets/rough_stein_stein_01__cliquets_01__01_cartesian_shard00_price_gradient/generation.yaml",
            "catalog/single_asset/equity/rough/rough_stein_stein/prices/cliquets/rough_stein_stein_01__cliquets_01__01_cartesian_shard00/recipe.yaml", PriceConstruction::CartesianProduct, {{
        {"model.risk_free_rate", {0.0005, pg::BumpScale::absolute}},
        {"model.dividend_yield", {0.0005, pg::BumpScale::absolute}},
        {"model.volatility_level", {0.005, pg::BumpScale::relative}},
        {"model.mean_reversion", {0.005, pg::BumpScale::relative}},
        {"model.volatility_of_volatility", {0.005, pg::BumpScale::relative}},
        {"model.hurst_exponent", {0.001, pg::BumpScale::absolute}},
        {"model.rho", {0.002, pg::BumpScale::absolute}},
        {"model.initial_volatility", {0.005, pg::BumpScale::relative}},
        {"product.participation_rate", {0.005, pg::BumpScale::relative}},
        {"product.local_floor", {0.002, pg::BumpScale::absolute}},
        {"product.local_cap", {0.002, pg::BumpScale::absolute}},
        {"product.global_floor", {0.002, pg::BumpScale::absolute}},
        {"product.global_cap", {0.002, pg::BumpScale::absolute}}
            }}, {1.0f / 504.0f, 2U}, false,
            pg::SensitivityOrders::first, {},
            pg::SensitivityStrategy::node_graph
        };
        recipe.shortest_json_decimals = true;
        const auto models = binding::load_models(recipe.model_input);
        const auto products = product::load_cliquets(recipe.product_input);
        using Graph = binding::CliquetNodeGraph<
            pg::SensitivityOrders::first, 16U>;
        const auto prepare = [](const auto& model_rows,
                                const auto& product_rows,
                                PriceConstruction construction,
                                pg::TimeConfiguration time,
                                const pg::PriceGradientConfiguration& selected) {
            return binding::prepare_rough_stein_stein_cliquet_sensitivities(
                model_rows, product_rows, construction, time, selected,
                {pg::SensitivityOrders::first});
        };
        return offline::pricing::price_gradients::execute_rough_graph_dataset<Graph>(
            recipe,
            {offline::cuda_tuning::PricingFamily::rough_fft,
             "rough_stein_stein", "cliquet", ""},
            11668828928029491200ULL, models, products, prepare,
            offline::cuda_tuning::kProductionPathsPerPrice, 1U); // Historical row geometry.
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
