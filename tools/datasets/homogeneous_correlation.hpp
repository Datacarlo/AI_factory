// Deterministic correlation scenarios for five equal-model equities and a short rate.
#pragma once
#include "correlation/dataset.hpp"
#include "tools/datasets/artifact_io.hpp"
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ai_factory::workbench::datasets {
inline void write_homogeneous_correlations(
    const std::string& model, const std::vector<std::string>& asset_factors,
    const std::string& id, const std::string& rate_name = "cir"
) {
    if(asset_factors.size()!=1U && asset_factors.size()!=2U)
        throw std::invalid_argument("Expected one or two factors per equity");
    const bool two_rates = rate_name == "g2";
    const std::size_t rate_index=5U*asset_factors.size();
    const std::size_t d=rate_index+(two_rates ? 2U : 1U);
    std::vector<std::string> names;
    for(unsigned i=0;i<5;++i)
        for(const auto& f:asset_factors)
            names.push_back(model+"_"+std::to_string(i)+"."+f);
    if (two_rates) {
        names.push_back("g2.x");
        names.push_back("g2.y");
    } else {
        names.push_back(rate_name+".rate");
    }
    constexpr std::array<std::array<double,5>,10> a{{
        {0,0,0,0,0},{.30,.30,.30,.30,.30},{.55,-.55,.55,-.55,.55},
        {.75,.75,.75,.75,.75},{.85,.68,-.55,-.35,.10},
        {.90,.65,.40,-.25,-.80},{.80,.80,.80,-.80,-.80},
        {.35,-.85,.90,.15,-.55},{.95,.95,.95,.95,.95},
        {.92,.92,-.92,-.92,-.92}}};
    constexpr std::array<double,10> rate{0,.20,-.15,-.25,.25,-.30,.35,-.40,.40,-.45};
    // A permutation of ten correlations spanning the G2 core range.
    constexpr std::array<double,10> rho_xy{
        -.40,-.15,-.65,-.30,-.75,-.10,-.50,-.05,-.60,-.25};
    nlohmann::ordered_json rows=nlohmann::ordered_json::array();
    for(unsigned s=0;s<10;++s) {
        // Common driver, five spot residuals, five vol residuals, up to two rate residuals.
        std::vector<std::array<double,13>> loading(d);
        for(unsigned i=0;i<5;++i) {
            auto& spot=loading[i*asset_factors.size()];
            spot[0]=a[s][i]; spot[1+i]=std::sqrt(1-a[s][i]*a[s][i]);
            if(asset_factors.size()==2U) {
                const double rho=-.55-.4*((s+2*i)%10)/9.;
                auto& vol=loading[i*2+1];
                for(unsigned k=0;k<12;++k) vol[k]=rho*spot[k];
                vol[6+i]=std::sqrt(1-rho*rho);
            }
        }
        auto& x=loading[rate_index];
        x[0]=rate[s];
        x[11]=std::sqrt(1-rate[s]*rate[s]);
        if (two_rates) {
            auto& y=loading[rate_index+1];
            y[0]=rho_xy[s]*x[0];
            y[11]=rho_xy[s]*x[11];
            y[12]=std::sqrt(1-rho_xy[s]*rho_xy[s]);
        }
        std::vector<double> dense(d*d);
        nlohmann::ordered_json matrix=nlohmann::ordered_json::array();
        for(std::size_t i=0;i<d;++i) {
            nlohmann::ordered_json row=nlohmann::ordered_json::array();
            for(std::size_t j=0;j<d;++j) {
                double v=0; for(unsigned k=0;k<(two_rates ? 13U : 12U);++k) v+=loading[i][k]*loading[j][k];
                dense[i*d+j]=v; row.push_back(v);
            }
            matrix.push_back(row);
        }
        correlation::packed_cholesky(dense,d);
        rows.push_back({{"id",format_row_id(s)},{"factors",names},{"matrix",matrix}});
    }
    const std::string output="datasets/parameters/correlation/"+id+".json";
    const std::string leaf="catalog/parameters/correlation/"+id;
    write_json_file(output,{{"database_id",id},{"row_count",10},{"correlations",rows}});
    correlation::load_matrices(output);
    nlohmann::ordered_json recipe={
        {"schema_version",1},{"kind","correlation_parameters"},{"dataset_id",id},
        {"generator",leaf+"/generator.cpp"},{"output",{{"path",output},{"format","json"}}},
        {"row_count",10},{"factor_order",names},{"construction",{
            {"method","Gram matrix of common and independent residual drivers"},
            {"spot_common_factor_loadings",a},{"rate_common_driver_loadings",rate},
            {"own_spot_volatility_correlation_range",asset_factors.size()==2U
                ? nlohmann::ordered_json({-.95,-.55}) : nlohmann::ordered_json::array()},
            {"positive_definite","Cholesky verified"}}}};
    if (two_rates) {
        auto& construction=recipe["construction"];
        construction["rate_common_driver_factor"]="g2.x";
        construction["g2_factor_correlations"]=rho_xy;
        construction["g2_second_driver"]="rho_xy * g2.x + sqrt(1 - rho_xy^2) * independent normal";
    }
    write_yaml_document(leaf+"/recipe.yaml",recipe);
    write_generation_receipt(leaf+"/generation.yaml",10,{{"method","latent-factor Gram matrix"}},0,0);
}
}
