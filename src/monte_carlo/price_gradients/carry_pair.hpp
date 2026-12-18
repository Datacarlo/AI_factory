// Rate and dividend slots shared by the device-prepared and lift graphs.
#pragma once

#include <algorithm>
#include <cstddef>

namespace ai_factory::workbench::monte_carlo::price_gradients {

// Host-selected slots, sorted by output order. Non-model parameters have
// codes outside the model adapter's range and can never form a carry pair.
struct CarryPair {
    std::size_t first{};
    std::size_t second{};

    constexpr bool selected() const { return first < second; }
};

template<typename HostPlan>
constexpr CarryPair select_carry_pair(const HostPlan& host) {
    constexpr auto names = HostPlan::Preparation::ModelAdapter::parameter_names;
    const auto count = host.sensitivity_count();
    std::size_t rate = count;
    std::size_t dividend = count;
    for (std::size_t i = 0U; i < count; ++i) {
        const auto code = host.sensitivities[i].parameter.code;
        if (code >= names.size()) continue;
        if (names[code] == "model.risk_free_rate") rate = i;
        if (names[code] == "model.dividend_yield") dividend = i;
    }
    if (rate == count || dividend == count) return {};
    return {std::min(rate, dividend), std::max(rate, dividend)};
}

}  // namespace ai_factory::workbench::monte_carlo::price_gradients
