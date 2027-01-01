// Generated Kou unconditional model-sample recipe.
#include "model/equity/markovian/kou/sample.cuh"
#include "tools/sampling/generated/kou_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::kou;
    auto recipe = sampling::recipe(
        "kou_samples_01",
        3'000'000U,
        1U,
        {11668827403316101120ULL, 11668827404389842944ULL, 11668827405463584768ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
