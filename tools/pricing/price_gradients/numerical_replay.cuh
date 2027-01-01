// Some historical datasets were repaired on a fixed set of result IDs.
// Keep the original plans, input arrays, row offsets and Philox streams in
// both passes. Only the primary pass owns the checkpoint and JSON writer.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <utility>
#include <type_traits>

int ai_factory_selected_main();

namespace ai_factory::numerical_replay {
static_assert(sizeof(mask) == 1 + 2 * ((total + 7) / 8));

inline bool uses_secondary(std::size_t row) {
    // Bytes in hexadecimal, least significant bit first within each byte.
    const auto c = mask[2 * (row / 8) + (row % 8 < 4)];
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
        throw std::invalid_argument("Invalid hexadecimal row mask");
    const auto nibble = c <= '9' ? c - '0' : 10 + c - 'a';
    return ((nibble >> (row % 4)) & 1) != 0;
}

// Only plain host buffers cross the two numerical namespaces. In particular,
// no model state, workspace or typed device pointer is shared between them.
struct SelectedRows {
    std::size_t start{}, width{}, stencil_size{};
    std::uint64_t seed{};
    std::vector<float> prices, errors, gradients, gradient_errors;
    std::vector<std::byte> stencils;

    template<class Stencil>
    void prepare(std::size_t rows, std::size_t k, std::uint64_t base_seed,
                 std::size_t resumed) {
        if (rows != total || resumed > rows || k == 0)
            throw std::invalid_argument("Numerical row mask does not match the dataset");
        std::size_t count = 0, pending = 0;
        for (std::size_t i = 0; i < rows; ++i) {
            if (uses_secondary(i)) {
                ++count;
                pending += i >= resumed;
            }
        }
        if (count != selected)
            throw std::invalid_argument("Wrong number of selected result IDs");
        start = resumed;
        width = k;
        stencil_size = sizeof(Stencil);
        seed = base_seed;
        if (pending && ai_factory_selected_main() != 0)
            throw std::runtime_error("Secondary numerical pass failed");
        if (pending && (prices.size() != rows || errors.size() != rows ||
            gradients.size() != rows*k || gradient_errors.size() != rows*k ||
            stencils.size() != rows*k*stencil_size))
            throw std::runtime_error("Secondary pass returned incomplete results");
    }

    template<class Result, class Stencil>
    void capture(Result&& result, const std::vector<Stencil>& represented) {
        static_assert(std::is_trivially_copyable_v<Stencil>);
        prices = std::move(result.prices);
        errors = std::move(result.price_errors);
        gradients = std::move(result.gradients);
        gradient_errors = std::move(result.gradient_errors);
        stencils.resize(represented.size()*sizeof(Stencil));
        std::memcpy(stencils.data(), represented.data(), stencils.size());
    }

    template<class Stencil>
    void restore(std::size_t row, std::size_t count,
                 float* p, float* se, float* g, float* ge, Stencil* s) const {
        static_assert(std::is_trivially_copyable_v<Stencil>);
        const auto upload = [](void* dst, const void* src, std::size_t bytes) {
            auto status = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        };
        upload(p+row, prices.data()+row, count*sizeof(float));
        upload(se+row, errors.data()+row, count*sizeof(float));
        upload(g+row*width, gradients.data()+row*width, count*width*sizeof(float));
        upload(ge+row*width, gradient_errors.data()+row*width, count*width*sizeof(float));
        upload(s+row*width, stencils.data()+row*width*stencil_size, count*width*stencil_size);
    }
};

inline SelectedRows transfer;

template<class Run>
void for_each_range(std::size_t offset, std::size_t count, Run run) {
    const auto end = offset + count;
    if (end > total || end < offset) throw std::out_of_range("Invalid replay range");
    while (offset < end) {
        const auto first = offset++;
        const auto alternate = uses_secondary(first);
        while (offset < end && uses_secondary(offset) == alternate) ++offset;
        run(first, offset-first, alternate);
    }
}
} // namespace ai_factory::numerical_replay
