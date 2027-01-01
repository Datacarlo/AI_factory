// Generated Bates unconditional model-sample recipe.
#include "model/equity/markovian/bates/sample.cuh"
#include "tools/sampling/generated/bates_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::bates;
    auto recipe = sampling::recipe(
        "bates_samples_01",
        3'000'000U,
        1U,
        {11668826771955908608ULL, 11668826773029650432ULL, 11668826774103392256ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
