// Generated G2 unconditional model-sample recipe.
#include "model/fixed_income/g2/sample.cuh"
#include "tools/sampling/generated/g2_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::g2;
    auto recipe = sampling::recipe(
        "g2_samples_01",
        3'000'000U,
        1U,
        {11668829069763411968ULL, 11668829070837153792ULL, 11668829071910895616ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
