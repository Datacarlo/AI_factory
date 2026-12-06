// Shared on-disk layout for single-asset and multi-asset price rows.
#pragma once

#include "tools/datasets/json_header.hpp"
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace ai_factory::workbench::datasets {

inline void write_shortest_json_value(std::ostream& out, const nlohmann::ordered_json& value) {
    if (value.is_number_float()) {
        const double number = value.get<double>();
        if (!std::isfinite(number)) throw std::invalid_argument("Non-finite price dataset value");
        const double magnitude = std::abs(number);
        // The published shortest-decimal rows use fixed notation in this range.
        const bool fixed = magnitude == 0 || (magnitude >= 1e-4 && magnitude < 1e16);
        char buffer[64];
        const auto result = std::to_chars(buffer, buffer + sizeof(buffer), number,
            fixed ? std::chars_format::fixed : std::chars_format::scientific);
        if (result.ec != std::errc{}) throw std::runtime_error("Cannot format JSON number");
        const std::string_view text(buffer, result.ptr - buffer);
        out << text;
        if (fixed && text.find('.') == text.npos) out << ".0";
    } else if (value.is_structured()) {
        const bool object = value.is_object();
        out << (object ? '{' : '[');
        bool first = true;
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (!first) out << ',';
            first = false;
            if (object) out << nlohmann::json(it.key()).dump() << ':';
            write_shortest_json_value(out, *it);
        }
        out << (object ? '}' : ']');
    } else {
        out << value.dump();
    }
}

inline void write_price_row(std::ostream& out, const nlohmann::ordered_json& row,
                            bool last, bool shortest_decimals) {
    out << "    {\n";
    std::size_t field = 0;
    for (const auto& [name, value] : row.items()) {
        out << "      " << nlohmann::json(name).dump() << ": ";
        if (shortest_decimals) write_shortest_json_value(out, value);
        else out << value.dump();
        if (++field != row.size()) out << ',';
        out << '\n';
    }
    out << "    }" << (last ? "\n" : ",\n");
}

template<class WriteRows>
void write_price_json(const std::filesystem::path& path, const nlohmann::ordered_json& header,
                      WriteRows&& write_rows) {
    if (!header.is_object() || header.empty() || header.contains("results"))
        throw std::invalid_argument("Price dataset header must exclude results");
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    const std::filesystem::path temporary = path.string() + ".tmp";
    try {
        std::ofstream out(temporary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        auto text = ordered_dataset_header(header).dump(2);
        text.resize(text.size() - 2);
        out << text << ",\n  \"results\": [\n";
        write_rows(out);
        out << "  ]\n}\n";
        out.close();
        std::filesystem::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

} // namespace ai_factory::workbench::datasets
