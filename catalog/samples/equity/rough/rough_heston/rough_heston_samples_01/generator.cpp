// Generated Rough-Heston unconditional model-sample recipe.
#include "model/equity/rough/rough_heston/sample.cuh"
#include "tools/sampling/generated/rough_heston_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::rough_heston;
    auto recipe = sampling::recipe(
        "rough_heston_samples_01",
        3'000'000U,
        1U,
        {11668828769115701248ULL, 11668828770189443072ULL, 11668828771263184896ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
