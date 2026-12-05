#pragma once

// ============================================================================
// L1-Tiled Google Highway Primitive Table (`kL1TileElems = 1024` = 8 KiB)
// ----------------------------------------------------------------------------
// Isolates multi-generation SIMD (SSE4 / AVX2 / AVX-512 / NEON, tail masking,
// and x86 `vzeroupper`) behind a flat C function-pointer table resolved once
// at startup. Scalar Unified64 emits outer 1024-element strip-mining loops on
// PulseGC L1 scratch tiles and calls these primitives directly by address.
// ============================================================================

#include <cstddef>
#include <cstdint>

namespace fulmen::substrate {

inline constexpr size_t kL1TileElems = 1024; // 1024 * 8B = 8 KiB per L1D tile

struct TileKernelTable {
    const char* target_name = "scalar";

    bool (*gather_pyfloat_f64)(void* const* items, uintptr_t pyfloat_tp, double* dst, size_t n) noexcept = nullptr;
    void (*add_f64)(double* dst, const double* a, const double* b, size_t n) noexcept = nullptr;
    void (*sub_f64)(double* dst, const double* a, const double* b, size_t n) noexcept = nullptr;
    void (*mul_f64)(double* dst, const double* a, const double* b, size_t n) noexcept = nullptr;
    void (*div_f64)(double* dst, const double* a, const double* b, size_t n) noexcept = nullptr;
    void (*scale_bias_f64)(double* dst, const double* x, double scale, double bias, size_t n) noexcept = nullptr;
    void (*fma_f64)(double* dst, const double* a, const double* b, const double* c, size_t n) noexcept = nullptr;
    void (*sqrt_f64)(double* dst, const double* a, size_t n) noexcept = nullptr;
    void (*abs_f64)(double* dst, const double* a, size_t n) noexcept = nullptr;

    double  (*sum_f64)(const double* a, size_t n) noexcept = nullptr;
    double  (*dot_f64)(const double* a, const double* b, size_t n) noexcept = nullptr;
    int64_t (*sum_i64)(const int64_t* a, size_t n) noexcept = nullptr;
};

const TileKernelTable& tile_kernels() noexcept;

} // namespace fulmen::substrate
