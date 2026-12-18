// Regression checks for observations, conditional pricing and the mixture law.
#include "cuda/check_cuda.cuh"
#include "model/equity/rough/log_modulated_rough_bergomi/price_gradients/conditional_terminal.cuh"
#include "model/equity/rough/log_modulated_rough_bergomi/price_gradients/defensive_sampling.cuh"
#include "model/equity/rough/rough_bergomi/dynamics_impl.cuh"
#include "model/equity/rough/rough_stein_stein/dynamics_impl.cuh"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {
using namespace ai_factory::workbench;
namespace lm = model::equity::log_modulated_rough_bergomi;
namespace lpg = lm::price_gradients;

// Compare every observation to the exact shift, including dates before maturity.
template<typename Policy>
__device__ bool check_carry(typename Policy::Parameters central) {
    using Path = volterra::price_gradients::GaussianCarryPath<Policy>;
    const float dt = 1.f / 504.f;
    auto bumped = central;
    bumped.risk_free_rate += 0.0005f;
    bumped.dividend_yield -= 0.0005f;
    const auto base = Path::prepare_scenario(central, central, dt);
    const auto shifted = Path::prepare_scenario(bumped, central, dt);
    auto a = Path::initial_state(base);
    auto b = Path::initial_state(shifted);
    for (unsigned i = 1; i <= 2520; ++i) {
        const float z = i % 2 ? 1.f : -1.f;
        Path::advance(base, .1f, .2f, z, -z, a);
        Path::advance(shifted, .1f, .2f, z, -z, b);
        const float shift = Path::log_spot(b) - Path::log_spot(a);
        if (!(fabsf(shift - .001f * dt * i) < 2.e-7f)) return false;
    }
    return true;
}

struct Result {
    float call, weight, weighted_spot;
    bool valid;
};

__global__ void check_estimators(Result* output) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    // Unit spot and strike, zero rates, constant 20% volatility, one year.
    const lm::ModelParameters p{1.f, 0.f, 0.f, .04f, 0.f, .1f, 0.f, 1.f, 2.f};
    bool valid = true;
    if (i == 0) {
        valid = check_carry<lm::PathPolicy>(p)
            && check_carry<model::equity::rough_bergomi::PathPolicy>(
                {1.f, .03f, .01f, .04f, .8f, .1f, -.7f})
            && check_carry<model::equity::rough_stein_stein::PathPolicy>(
                {1.f, .03f, .01f, .2f, .3f, .4f, .1f, -.7f, .32f});
    }
    using C = lpg::ConditionalPath;
    using D = lpg::DefensivePath;
    using Payoff = lpg::ConditionalPayoff<product::EuropeanOptionGradientPathPolicy<OptionSide::call>>;
    const auto key = philox::make_key(4815U);
    const auto cm = C::prepare_model(p, .25f);
    const auto dm = D::prepare_scenario(p, p, .25f);
    auto c = C::initial_state(cm);
    auto d = D::initial_state(dm, key, i);
    philox::UniformSequence rng(key, i);
    philox::NormalPairCache cache;
    for (int step = 0; step < 4; ++step) {
        const float z = philox::next_normal(rng, cache);
        C::advance(cm, 0.f, 0.f, 0.f, z, c);
        D::advance(dm, 0.f, 0.f, 0.f, z, d);
    }
    output[i] = {Payoff::finalize<C>({1.f, 1.f}, c, {}), d.weight(),
                 d.weight() * D::spot(d), valid};
}
}

int main() {
    int devices = 0;
    const auto err = cudaGetDeviceCount(&devices);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) return 77;
    check_cuda(err, "CUDA devices");
    if (devices == 0) return 77;
    constexpr int n = 1 << 18;
    std::vector<Result> results(n);
    Result* device = nullptr;
    check_cuda(cudaMalloc(&device, n * sizeof(Result)), "allocate results");
    check_estimators<<<n / 256, 256>>>(device);
    check_cuda(cudaMemcpy(results.data(), device, n * sizeof(Result), cudaMemcpyDeviceToHost),
               "read log-Bergomi estimates");
    check_cuda(cudaFree(device), "release results");
    double mass = 0., forward = 0.;
    const double exact = std::erf(.1 / std::sqrt(2.));
    for (auto r : results) {
        if (!r.valid) throw std::runtime_error("Incorrect deterministic carry at an observation");
        if (!(std::abs(r.call - exact) < 2.e-6))
            throw std::runtime_error("Conditional price differs from Black-Scholes");
        if (!(r.weight >= 0.f && r.weight <= 2.f))
            throw std::runtime_error("Invalid defensive weight");
        mass += r.weight;
        forward += r.weighted_spot;
    }
    if (!(std::abs(mass / n - 1.) < .002 && std::abs(forward / n - 1.) < .002))
        throw std::runtime_error("Defensive sampling changed mass or forward");
}
