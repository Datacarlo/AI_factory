// Generated CIR unconditional model-sample recipe.
#include "model/fixed_income/cir/sample.cuh"
#include "tools/sampling/generated/cir_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::cir;
    auto recipe = sampling::recipe(
        "cir_samples_01",
        3'000'000U,
        1U,
        {11668829052583542784ULL, 11668829053657284608ULL, 11668829054731026432ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
