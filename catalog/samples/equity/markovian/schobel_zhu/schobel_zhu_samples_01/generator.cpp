// Generated Schobel-Zhu unconditional model-sample recipe.
#include "model/equity/markovian/schobel_zhu/sample.cuh"
#include "tools/sampling/generated/schobel_zhu_sample_generation.cuh"

int main(int argc, char** argv) {
    using namespace ai_factory::workbench;
    namespace sampling = offline::sampling::schobel_zhu;
    auto recipe = sampling::recipe(
        "schobel_zhu_samples_01",
        3'000'000U,
        1U,
        {11668827961661849600ULL, 11668827962735591424ULL, 11668827963809333248ULL}
    );
    recipe.legacy_time_convention = true;
    return sampling::generate(argc, argv, recipe);
}
