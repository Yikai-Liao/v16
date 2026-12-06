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

namespace v16::substrate {

inline constexpr size_t kL1TileElems = 1024; // 1024 * 8B = 8 KiB per L1D tile

struct TileKernelTable {
    const char* target_name = "scalar";

    // Language-neutral typed f64 gather: checks `*(uintptr_t*)(p + type_off) == expected_type`
    // and copies `*(double*)(p + val_off)` into `dst[i]`. Returns false on first mismatch.
    bool (*gather_typed_f64)(void* const* items, size_t type_off, uintptr_t expected_type,
                             size_t val_off, double* dst, size_t n) noexcept = nullptr;

    void (*add_f64)(double* dst, const double* a, const double* b, size_t n) noexcept = nullptr;
    void (*sub_f64)(double* dst, const double* a, const double* b, size_t n) noexcept = nullptr;
    void (*mul_f64)(double* dst, const double* a, const double* b, size_t n) noexcept = nullptr;
    void (*div_f64)(double* dst, const double* a, const double* b, size_t n) noexcept = nullptr;
    void (*scale_bias_f64)(double* dst, const double* x, double scale, double bias, size_t n) noexcept = nullptr;
    void (*fma_f64)(double* dst, const double* a, const double* b, const double* c, size_t n) noexcept = nullptr;
    void (*sqrt_f64)(double* dst, const double* a, size_t n) noexcept = nullptr;
    void (*abs_f64)(double* dst, const double* a, size_t n) noexcept = nullptr;

    double (*sum_f64)(const double* a, size_t n) noexcept = nullptr;
    double (*dot_f64)(const double* a, const double* b, size_t n) noexcept = nullptr;

    // Overflow-checked integer L1-tile kernels with `acc |= (v ^ (v >> 63))` sign-magnitude
    // OR-reduction and exact `i16`/`i32` narrowing (returns false on int64 overflow).
    uint64_t (*sign_mag_or_i64)(const int64_t* a, size_t n) noexcept = nullptr;
    bool (*sum_i64_checked)(const int64_t* a, size_t n, int64_t* out_sum) noexcept = nullptr;
    bool (*add_i64_checked)(int64_t* dst, const int64_t* a, const int64_t* b, size_t n) noexcept = nullptr;
    bool (*dot_i64_checked)(const int64_t* a, const int64_t* b, size_t n, int64_t* out_sum) noexcept = nullptr;
};

[[nodiscard]] const TileKernelTable& tile_kernels() noexcept;

} // namespace v16::substrate
