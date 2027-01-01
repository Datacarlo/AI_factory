// Simulate a secondary valuation pass without requiring a GPU.
namespace ai_factory::numerical_replay {
inline constexpr unsigned total = 13, selected = 6;
inline constexpr char mask[] = "9311"; // 0, 1, 4, 7, 8, 12
}
#include "tools/pricing/price_gradients/numerical_replay.cuh"
#include <array>
#include <stdexcept>
#include <vector>

namespace replay = ai_factory::numerical_replay;
static int calls;
static bool fail;
int ai_factory_selected_main() {
    ++calls;
    if (fail) return 1;
    auto& rows = replay::transfer;
    rows.prices.resize(replay::total);
    rows.errors.resize(replay::total);
    rows.gradients.resize(replay::total * rows.width);
    rows.gradient_errors.resize(replay::total * rows.width);
    rows.stencils.resize(replay::total * rows.width * rows.stencil_size);
    return 0;
}

static void require(bool condition) {
    if (!condition) throw std::logic_error("Invalid replay selection");
}

int main() {
    constexpr std::array expected{
        true,true,false,false,true,false,false,true,true,false,false,false,true
    };
    for (unsigned first = 0; first <= replay::total; ++first) {
        for (unsigned end = first; end <= replay::total; ++end) {
            unsigned next = first;
            replay::for_each_range(first,end-first,[&](auto offset, auto count, bool selected) {
                require(next == offset && count && next+count <= end);
                for (unsigned j = 0; j < count; ++j) require(expected[next++] == selected);
            });
            require(next == end);
        }
    }
    auto& t = replay::transfer;
    t.prepare<float>(13, 3, 42, 13);
    require(calls == 0);
    t.prepare<float>(13, 3, 42, 8);
    require(calls == 1 && t.start == 8 && t.seed == 42 && t.width == 3);
    try { t.prepare<float>(12, 3, 42, 0); return 1; }
    catch (const std::invalid_argument&) {}
    try { replay::for_each_range(11, 3, [](auto,auto,bool){}); return 1; }
    catch (const std::out_of_range&) {}
    fail = true;
    try { t.prepare<float>(13, 3, 42, 0); return 1; }
    catch (const std::runtime_error&) {}
}
