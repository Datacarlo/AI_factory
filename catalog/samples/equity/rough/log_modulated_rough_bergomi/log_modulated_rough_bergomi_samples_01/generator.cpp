// Generated Log-modulated rough-Bergomi unconditional model-sample recipe.
#include "model/equity/rough/log_modulated_rough_bergomi/sample.cuh"
#include "tools/sampling/generated/log_modulated_rough_bergomi_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::log_modulated_rough_bergomi;
    auto recipe = sampling::recipe(
        "log_modulated_rough_bergomi_samples_01",
        3'000'000U,
        1U,
        {11668828369683742720ULL, 11668828370757484544ULL, 11668828371831226368ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
