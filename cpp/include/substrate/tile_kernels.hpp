// SPDX-License-Identifier: MIT
#pragma once

// ============================================================================
// L1-Tiled Google Highway Primitive Table (`kL1TileElems = 1024` = 8 KiB)
// ----------------------------------------------------------------------------
// Isolates mandatory multi-target Google Highway SIMD (`HWY_DYNAMIC_DISPATCH`:
// SSE4 / AVX2 / AVX-512 / NEON / SVE2, tail masking, and x86 `vzeroupper`)
// behind a flat C function-pointer table resolved once at startup. Public
// headers stay thin and strictly free of `<hwy/...>` and `<Python.h>`.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <span>

#include "substrate/abi.hpp"
#include "substrate/debug.hpp"

namespace v16::substrate {

using stream_view = ::v16_stream_view;
using strip_mode  = ::v16_strip_mode;

inline constexpr size_t kL1TileElems = 1024;   // 1024 * 8B = 8 KiB per L1D tile

struct TileKernelTable {
    const char* target_name = "scalar";

    // Language-neutral typed f64 gather: checks `*(uintptr_t*)(p + type_off) == expected_type`
    // and copies `*(double*)(p + val_off)` into `dst[i]`. Returns false on first mismatch.
    bool (*gather_typed_f64)(
        void* const* items,
        size_t       type_off,
        uintptr_t    expected_type,
        size_t       val_off,
        double*      dst,
        size_t       n
    ) noexcept = nullptr;

    void (*scale_bias_f64)(
        double* dst, const double* x, double scale, double bias, size_t n
    ) noexcept                                                             = nullptr;
    double (*sum_f64)(const double* a, size_t n) noexcept                  = nullptr;
    double (*dot_f64)(const double* a, const double* b, size_t n) noexcept = nullptr;
};

[[nodiscard]] const TileKernelTable& tile_kernels() noexcept;

// Classifies 1..V16_MAX_STREAMS 1D buffer views for `stream_kernel` entry routing.
// Normalizes per-view routing flags (`V16_STREAM_CONTIGUOUS`, `V16_STREAM_EXACT_INPLACE_ALIAS`,
// `V16_STREAM_STRIDED_GATHER_SAFE`, `V16_STREAM_SHIFTED_HAZARD_OVERLAP`) in place and routes any
// shifted/write-write/cross-width overlap, negative or non-integral byte stride, non-unit write
// stride, misaligned base, or gather-range overflow to `V16_STRIP_MODE_HAZARD_SCALAR`.
[[nodiscard]] strip_mode classify_stream_views(std::span<stream_view> views) noexcept;

}   // namespace v16::substrate
