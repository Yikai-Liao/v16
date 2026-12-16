// SPDX-License-Identifier: MIT
#pragma once

// Google Highway multi-target dispatch table and 1D stream_view aliasing/stride classifier (D7).

#include <cstddef>
#include <cstdint>
#include <span>

#include "substrate/abi.hpp"
#include "substrate/debug.hpp"

namespace v16::substrate {

using stream_view = ::v16_stream_view;
using strip_mode  = ::v16_strip_mode;

inline constexpr size_t kL1TileElems = 1024;

struct TileKernelTable {
    const char* target_name = "scalar";
    void (*scale_bias_f64)(double* dst, const double* x, double scale, double bias,
                           size_t n) noexcept = nullptr;
};

[[nodiscard]] const TileKernelTable& tile_kernels() noexcept;
[[nodiscard]] strip_mode classify_stream_views(std::span<stream_view> views) noexcept;

} // namespace v16::substrate
