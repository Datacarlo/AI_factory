// Generated rough_sabr straddle first-order rough graph recipe.
#include "model/equity/rough/rough_sabr/product/straddle_price_gradients.cuh"
#include "model/equity/rough/rough_sabr/product/straddle.cuh"
#include "model/equity/rough/rough_sabr/dataset.hpp"
#include "product/straddle/dataset.hpp"
#include "tools/pricing/price_gradients/rough_generation.cuh"

int main() {
    using namespace ai_factory::workbench;
    namespace pg = price_gradients;
    namespace binding = model::equity::rough_sabr;
    try {
        datasets::price_gradients::Recipe recipe{
            "datasets/parameters/model/equity/rough/rough_sabr/parameters/rough_sabr_01.json", "datasets/parameters/product/straddle/straddles_01_shard00.json", "datasets/equity/rough/rough_sabr/straddles/rough_sabr_straddles_04.json", "catalog/equity/rough/rough_sabr/straddles/rough_sabr_straddles_04/generation.yaml",
            "catalog/equity/rough/rough_sabr/prices/straddles/rough_sabr_straddles_03/recipe.yaml", PriceConstruction::CartesianProduct, {{
        {"model.spot", {0.005, pg::BumpScale::relative}},
        {"model.risk_free_rate", {0.0005, pg::BumpScale::absolute}},
        {"model.dividend_yield", {0.0005, pg::BumpScale::absolute}},
        {"model.xi_0", {0.001, pg::BumpScale::absolute}},
        {"model.eta", {0.005, pg::BumpScale::relative}},
        {"model.hurst_exponent", {0.001, pg::BumpScale::absolute}},
        {"model.rho", {0.002, pg::BumpScale::absolute}},
        {"model.beta", {0.002, pg::BumpScale::absolute}},
        {"product.strike", {0.005, pg::BumpScale::relative}},
        {"product.maturity_years", {0.001984126984126984, pg::BumpScale::absolute}}
            }}, {1.0f / 504.0f, 2U}, false,
            pg::SensitivityOrders::first, {},
            pg::SensitivityStrategy::node_graph
        };
        const auto models = binding::load_models(recipe.model_input);
        const auto products = product::load_straddles(recipe.product_input);
        using Graph = binding::StraddleNodeGraph<
            pg::SensitivityOrders::first, 16U>;
        const auto prepare = [](const auto& model_rows,
                                const auto& product_rows,
                                PriceConstruction construction,
                                pg::TimeConfiguration time,
                                const pg::PriceGradientConfiguration& selected) {
            return binding::prepare_rough_sabr_straddle_sensitivities(
                model_rows, product_rows, construction, time, selected,
                {pg::SensitivityOrders::first});
        };
        return offline::pricing::price_gradients::execute_rough_graph_dataset<Graph>(
            recipe,
            {offline::cuda_tuning::PricingFamily::rough_fft,
             "rough_sabr", "straddle", ""},
            11668828876489883648ULL, models, products, prepare,
            offline::cuda_tuning::kProductionPathsPerPrice, 1U); // Historical row geometry.
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
