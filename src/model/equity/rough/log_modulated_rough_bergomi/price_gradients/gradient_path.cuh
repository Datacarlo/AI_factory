// Coupled log-Bergomi paths for finite differences.
#pragma once

#include "model/equity/rough/log_modulated_rough_bergomi/dynamics_impl.cuh"
#include "volterra/price_gradients/gaussian_carry_path.cuh"

namespace ai_factory::workbench::model::equity::log_modulated_rough_bergomi::price_gradients {

using GradientPath = volterra::price_gradients::GaussianCarryPath<PathPolicy>;

}  // namespace ai_factory::workbench::model::equity::log_modulated_rough_bergomi::price_gradients
