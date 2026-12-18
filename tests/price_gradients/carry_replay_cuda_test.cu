// A stored American exercise spot must be shifted at its own stopping time.
#include "model/equity/markovian/bates/price_gradients/coupled_dynamics_impl.cuh"
#include "model/equity/markovian/heston/price_gradients/coupled_dynamics_impl.cuh"
#include "longstaff_schwartz/price_gradients/device_prepared_fixed_step_frozen_exercise_replay.cuh"

#include <cmath>
#include <cstdio>

namespace {
using namespace ai_factory::workbench;
namespace ls = longstaff_schwartz::price_gradients;
namespace eq = model::equity;
constexpr float bump = 0.0005f;

template<typename Dynamics>
struct Node {
    typename Dynamics::ModelParameters model{};
    float simulation_spot = 1.0f;
    float spot_scale = 1.0f;
    bool reuse_central = false;
};

template<typename Dynamics>
__global__ void frozen_spots(float* results) {
    using Replay = ls::DevicePreparedFixedStepFrozenExerciseReplay<Dynamics, 3U>;
    price_gradients::SensitivityNodes<Node<Dynamics>, 3U> nodes{};
    // First exercise at day 2, followed by 5-day intervals.
    for (unsigned int i = 0; i < 3; ++i) {
        auto& m = nodes[i].model;
        m.spot = 1.0f;
        m.initial_variance = m.theta = 0.04f;
        m.risk_free_rate = 0.03f;
        m.dividend_yield = 0.01f;
        m.gamma = 0.35f;
        m.kappa = 2.0f;
        m.rho = -0.7f;
        if constexpr (requires { m.jump_intensity; }) {
            m.jump_intensity = 0.5f;
            m.jump_log_mean = -0.1f;
            m.jump_log_volatility = 0.2f;
        }
        float& coordinate = blockIdx.x == 0 ? m.risk_free_rate : m.dividend_yield;
        if (i != 0) coordinate += i == 1 ? -bump : bump;
    }
    const auto plan = Replay::prepare(nodes, 3U, {1.f/504.f, 2.f/252.f, 5.f/252.f});
    const auto values = Replay::evaluate(plan, {threadIdx.x, 1.25f}, {1U, 2U}, 0U, 4U, 10U);
    for (unsigned int i = 0; i < 3; ++i) {
        results[(blockIdx.x * blockDim.x + threadIdx.x) * 3 + i] = values[i];
    }
}

template<typename Dynamics>
bool check() {
    constexpr unsigned dates = 51;
    float values[2 * dates * 3];
    float* device = nullptr;
    if (cudaMalloc(&device, sizeof(values)) != cudaSuccess) return false;
    frozen_spots<Dynamics><<<2, dates>>>(device);
    const auto result = cudaMemcpy(values, device, sizeof(values), cudaMemcpyDeviceToHost);
    cudaFree(device);
    if (result != cudaSuccess) return false;
    for (unsigned k = 0; k < 2; ++k) {
        for (unsigned date = 0; date < dates; ++date) {
            const double t = (2.0 + 5.0 * date) / 252.0;
            for (unsigned i = 0; i < 3; ++i) {
                const double change = i == 0 ? 0.0 : (i == 1 ? -bump : bump);
                const double expected = 1.25 * std::exp((k == 0 ? change : -change) * t);
                const float value = values[(k * dates + date) * 3 + i];
                if (!std::isfinite(value) || std::abs(value - expected) > 3.e-7) {
                    std::fprintf(stderr, "coordinate %u, observation %u, node %u: %.9g vs %.9g\n",
                                 k, date, i, value, expected);
                    return false;
                }
            }
        }
    }
    return true;
}
}  // namespace

int main() {
    return check<eq::heston::price_gradients::CoupledDynamics>()
        && check<eq::bates::price_gradients::CoupledDynamics>() ? 0 : 1;
}
