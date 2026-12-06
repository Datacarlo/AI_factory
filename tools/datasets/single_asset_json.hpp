// Single-asset publication format. Simulation and row selection live elsewhere.
#pragma once

#include "tools/datasets/price_json.hpp"
#include "tools/datasets/european_implied_volatility.hpp"
#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <ostream>
#include <vector>

namespace ai_factory::workbench::datasets {

inline nlohmann::ordered_json single_asset_observation(
    std::size_t id,
    const nlohmann::ordered_json& model,
    const nlohmann::ordered_json& product,
    const nlohmann::ordered_json* curve = nullptr
) {
    nlohmann::ordered_json row = {
        {"id", id}, {"model_id", model.at("id")}, {"product_id", product.at("id")},
    };
    if (curve != nullptr) row["curve_id"] = curve->at("id");
    row["model_parameters"] = model.at("parameters");
    row["product_parameters"] = product.at("parameters");
    if (curve != nullptr) row["curve_parameters"] = curve->at("parameters");
    return row;
}

template<class MakeRow>
void write_single_asset_json(
    const std::filesystem::path& path,
    const nlohmann::ordered_json& header,
    std::size_t count,
    MakeRow&& make_row,
    bool shortest_decimals = false
) {
    write_price_json(path, header, [&](std::ostream& stream) {
        if (include_european_iv_in_output && has_european_volatility(header)) {
            constexpr size_t batch_size = 4096;
            for (size_t first = 0; first < count; first += batch_size) {
                std::vector<nlohmann::ordered_json> rows;
                const size_t size = std::min(batch_size, count - first);
                rows.reserve(size);
                for (size_t i = 0; i < size; ++i) rows.push_back(make_row(first + i));
                enrich_european_rows(header, rows);
                for (size_t i = 0; i < size; ++i)
                    write_price_row(stream, rows[i], first + i + 1 == count, shortest_decimals);
            }
        } else {
            for (size_t i = 0; i < count; ++i)
                write_price_row(stream, make_row(i), i + 1 == count, shortest_decimals);
        }
    });
}

} // namespace ai_factory::workbench::datasets
