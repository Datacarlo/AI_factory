// Generated Merton unconditional model-sample recipe.
#include "model/equity/markovian/merton/sample.cuh"
#include "tools/sampling/generated/merton_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::merton;
    auto recipe = sampling::recipe(
        "merton_samples_01",
        3'000'000U,
        1U,
        {11668827545050021888ULL, 11668827546123763712ULL, 11668827547197505536ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
