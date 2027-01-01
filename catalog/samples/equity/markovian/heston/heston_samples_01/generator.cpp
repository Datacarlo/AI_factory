// Generated Heston unconditional model-sample recipe.
#include "model/equity/markovian/heston/sample.cuh"
#include "tools/sampling/generated/heston_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::heston;
    auto recipe = sampling::recipe(
        "heston_samples_01",
        3'000'000U,
        1U,
        {11668827128438194176ULL, 11668827129511936000ULL, 11668827130585677824ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
