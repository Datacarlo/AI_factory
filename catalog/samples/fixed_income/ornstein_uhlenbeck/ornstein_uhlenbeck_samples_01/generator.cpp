// Generated Ornstein-Uhlenbeck unconditional model-sample recipe.
#include "model/fixed_income/ornstein_uhlenbeck/sample.cuh"
#include "tools/sampling/generated/ornstein_uhlenbeck_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::ornstein_uhlenbeck;
    auto recipe = sampling::recipe(
        "ornstein_uhlenbeck_samples_01",
        3'000'000U,
        1U,
        {11668829138482888704ULL, 11668829139556630528ULL, 11668829140630372352ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
