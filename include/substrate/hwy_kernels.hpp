#pragma once

#include <cstddef>
#include <cstdint>

namespace fulmen::substrate::hwy_kernels {

int64_t sum_i64(const int64_t* data, size_t n) noexcept;
double sum_f64(const double* data, size_t n) noexcept;
double dot_f64(const double* a, const double* b, size_t n) noexcept;
size_t count_byte_u8(const uint8_t* data, size_t n, uint8_t needle) noexcept;

bool stable_argsort_f64(const double* keys, uint32_t* out_indices, size_t n, int descending) noexcept;
void stable_argsort_i64(const int64_t* keys, uint32_t* out_indices, size_t n, int descending) noexcept;
const char* active_simd_target_name() noexcept;

} // namespace fulmen::substrate::hwy_kernels
