// Precompute the singular-cell correlation for non-power Gaussian kernels.
#pragma once

#include "correlation/dataset.hpp"
#include "multi_asset/rough_pack.cuh"
#include "volterra/fractional_resolvent_hybrid_kernel.cuh"
#include "volterra/log_modulated_hybrid_kernel.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <type_traits>
#include <vector>

namespace ai_factory::workbench::offline::pricing {

// Conditional on the Brownian increment the kernel is K - mean(K).
// With t = dt exp(-y), use sqrt(t) K(t) in L2(dy). The constant
// function on the cell becomes exp(-y/2), of unit norm. Positive
// scale factors cancel in the correlation.
namespace joint_cell {
struct Shape {
    double h, scale, power;
    double corner() const { return power > 0 ? 1.0 / scale : 0.0; }
    double operator()(double log_t) const {
        if (power > 0)
            return std::exp(h * log_t) * std::pow(std::max(-log_t * scale, 1.), -power);
        using Kernel = volterra::FractionalResolventHybridKernelPolicy;
        const double alpha = h + .5;
        return std::exp(h * log_t) * Kernel::mittag_leffler_alpha_alpha(
            float(alpha), float(-scale * std::exp(alpha * log_t)));
    }
};

template<typename Kernel, typename Model>
Shape shape(const Model& p) {
    if constexpr (std::is_same_v<Kernel, volterra::LogModulatedHybridKernelPolicy>)
        return {p.hurst_exponent, p.log_modulation_scale, p.log_modulation_power};
    else {
        static_assert(std::is_same_v<Kernel, volterra::FractionalResolventHybridKernelPolicy>);
        const double h = p.hurst_exponent;
        return {h, p.mean_reversion * std::sqrt(2*h) * std::tgamma(h+.5), 0.};
    }
}

// Split at every modulation kink. Use 16-point Gauss-Legendre on
// geometric intervals and a rational map on the final infinite tail.
template<std::size_t N>
std::array<double,N*N> residual_correlations(const std::array<Shape,N>& shapes, double dt) {
    constexpr double x[] = {.09501250983763744,.2816035507792589,.4580167776572274,.6178762444026438,
                            .755404408355003,.8656312023878318,.9445750230732326,.9894009349916499};
    constexpr double w[] = {.1894506104550685,.1826034150449236,.1691565193950025,.1495959888165767,
                            .1246289712555339,.0951585116824928,.0622535239386479,.0271524594117541};
    const double log_dt = std::log(dt);
    std::vector<double> knots{0,1,2,4,8,16,32,64,128,256,512,1024};
    for (auto s : shapes) if (s.corner()+log_dt > 0) knots.push_back(s.corner()+log_dt);
    std::sort(knots.begin(),knots.end());
    std::array<double,N*N> gram{};
    std::array<double,N> means{}, values{};
    for (std::size_t k=0;k<knots.size();++k) {
        const double lo=knots[k];
        const bool tail=k+1==knots.size();
        for (int q=0;q<8;++q) for (double sign : {-1.,1.}) {
            const double u=.5*(1+sign*x[q]);
            const double y=tail?lo/(1-u):lo+u*(knots[k+1]-lo);
            const double weight=.5*w[q]*(tail?lo/((1-u)*(1-u)):knots[k+1]-lo);
            const double constant=std::exp(-.5*y);
            for (std::size_t i=0;i<N;++i) {
                values[i]=shapes[i](log_dt-y);
                means[i]+=weight*constant*values[i];
                for (std::size_t j=0;j<=i;++j) gram[i*N+j]+=weight*values[i]*values[j];
            }
        }
    }
    for (std::size_t i=0;i<N;++i) {
        const double var=gram[i*N+i]-means[i]*means[i];
        if (!(var>0)) throw std::invalid_argument("Degenerate conditional Volterra variance");
        values[i]=std::sqrt(var);
        for (std::size_t j=0;j<=i;++j)
            gram[i*N+j]=(gram[i*N+j]-means[i]*means[j])/(values[i]*values[j]);
    }
    return gram;
}

template<typename Pack> struct Table { static constexpr bool available=false; };

template<typename Policy, typename... Rest>
struct Table<simulation::MultiRoughPack<Policy,Rest...>> {
    using Kernel=typename Policy::KernelPolicy;
    static constexpr bool available=sizeof...(Rest)>0 && (std::is_same_v<Policy,Rest> && ...)
        && (std::is_same_v<Kernel,volterra::FractionalResolventHybridKernelPolicy>
            || std::is_same_v<Kernel,volterra::LogModulatedHybridKernelPolicy>);
    static constexpr std::size_t N=1+sizeof...(Rest), width=N*(N+1)/2;
    using Key=std::array<unsigned,N>;
    using Shapes=std::array<Shape,N>;

    template<std::size_t I=0,typename Host>
    static void collect(Shapes& out,const Host& host,const Key& key) {
        out[I]=shape<Kernel>(host.models.at(key[I]));
        if constexpr (I+1<N) collect<I+1>(out,host.tail,key);
    }

    template<typename Host,typename Plan>
    static std::vector<float> prepare(const Host& host,const Plan& plan,unsigned start,
                                     const std::vector<correlation::MatrixRow>& matrices,float dt) {
        static_assert(N<=32);
        std::map<Key,std::array<double,N*N>> cache;
        std::vector<float> result;
        result.reserve(width*plan.result_count);
        for (unsigned row=0; row<plan.result_count; ++row) {
            Key key;
            for (unsigned i=0;i<N;++i) key[i]=plan.selectors[start+i].select(row);
            auto [entry,fresh]=cache.try_emplace(key);
            if (fresh) {
                Shapes shapes;
                collect(shapes,host,key);
                entry->second=residual_correlations(shapes,dt);
            }
            const auto& lower=matrices.at(plan.selectors[start+N+2].select(row)).lower;
            std::vector<double> matrix(N*N,1.);
            for (unsigned i=0;i<N;++i) for (unsigned j=0;j<i;++j) {
                double rho=0;
                for (unsigned k=0;k<=j;++k)
                    rho+=double(lower[i*(i+1)/2+k])*lower[j*(j+1)/2+k];
                matrix[i*N+j]=matrix[j*N+i]=rho*entry->second[i*N+j];
            }
            const auto packed=correlation::packed_cholesky(matrix,N);
            result.insert(result.end(),packed.begin(),packed.end());
        }
        return result;
    }

    const float* rows;
    __device__ unsigned prepare(unsigned row,unsigned factor,const float*,float* out) const {
        const float* src=rows+row*width+factor*(factor+1)/2;
        for (unsigned i=0;i<=factor;++i) out[i]=src[i];
        return factor+1;
    }
};
} // namespace joint_cell
} // namespace ai_factory::workbench::offline::pricing
