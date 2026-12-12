// SPDX-License-Identifier: MIT
#pragma once

// Single pure scalar evaluation authority for v16::prim constant folding and resume_boxed (D1/D20).
// Leaks zero Python, Highway, or OS headers.

#include <cmath>
#include <cstdint>
#include "substrate/abi.hpp"

namespace v16::prim {

inline constexpr int64_t MAX_EXACT_F64_INT = int64_t{1} << 53;
enum class scalar_status : uint8_t { ok = 0, overflow = 1, zero_div = 2, domain_err = 3 };
enum class scalar_cmp : uint8_t { eq = 0, ne = 1, lt = 2, le = 3, gt = 4, ge = 5 };
enum class scalar_op : uint8_t {
    i64_add = 0, i64_sub, i64_mul, i64_neg, i64_abs, i64_floordiv, i64_mod, i64_lshift, i64_rshift,
    i64_bit_and, i64_bit_or, i64_bit_xor, i64_bit_not, f64_add, f64_sub, f64_mul, f64_truediv,
    f64_floordiv, f64_mod, f64_neg, f64_abs, f64_sqrt, f64_hypot, int_to_f64_ieee,
    i64_to_f64_exact, floor_f64_to_i64, ceil_f64_to_i64,
};
struct scalar_eval_res {
    scalar_status status = scalar_status::ok;
    v16_val_slot  val{};
};

[[nodiscard]] constexpr int64_t floordiv_i64_nonzero(int64_t a, int64_t b) noexcept {
    if (b == -1) return (a == INT64_MIN) ? 0 : -a;
    int64_t       q = a / b;
    const int64_t r = a % b;
    if (r != 0 && ((r ^ b) < 0)) --q;
    return q;
}
[[nodiscard]] constexpr int64_t mod_i64_nonzero(int64_t a, int64_t b) noexcept {
    if (b == -1) return 0;
    int64_t r = a % b;
    if (r != 0 && ((r ^ b) < 0)) r += b;
    return r;
}
[[nodiscard]] inline double floordiv_f64_nonzero(double a, double b) noexcept {
    if (std::isnan(a) || std::isnan(b)) [[unlikely]] return a + b;
    const double mod = std::fmod(a, b);
    double       div = (a - mod) / b;
    if (mod != 0.0 && ((b < 0.0) != (mod < 0.0))) div -= 1.0;
    if (div == 0.0) return std::copysign(0.0, a / b);
    const double fd = std::floor(div);
    return (div - fd > 0.5) ? (fd + 1.0) : fd;
}
[[nodiscard]] inline double mod_f64_nonzero(double a, double b) noexcept {
    if (std::isnan(a) || std::isnan(b)) [[unlikely]] return a + b;
    const double mod = std::fmod(a, b);
    if (mod == 0.0) return std::copysign(0.0, b);
    return (!std::isnan(mod) && ((b < 0.0) != (mod < 0.0))) ? (mod + b) : mod;
}
[[nodiscard]] double cpython_hypot(double x, double y) noexcept;
[[nodiscard]] constexpr bool try_i64_to_f64_exact(int64_t x, double& f) noexcept {
    return x >= -MAX_EXACT_F64_INT && x <= MAX_EXACT_F64_INT && (f = static_cast<double>(x), true);
}
[[nodiscard]] scalar_eval_res eval_scalar_prim(scalar_op op, v16_val_slot a,
                                               v16_val_slot b = {}) noexcept;
[[nodiscard]] inline scalar_eval_res floor_f64_to_i64(double x) noexcept {
    return eval_scalar_prim(scalar_op::floor_f64_to_i64, {.f64 = x});
}
[[nodiscard]] inline scalar_eval_res ceil_f64_to_i64(double x) noexcept {
    return eval_scalar_prim(scalar_op::ceil_f64_to_i64, {.f64 = x});
}
[[nodiscard]] bool eval_mixed_cmp(scalar_cmp pred, int64_t lhs_i64, double rhs_f64) noexcept;
[[nodiscard]] inline bool eval_mixed_cmp_f64_i64(scalar_cmp p, double f, int64_t x) noexcept {
    const auto u = static_cast<uint8_t>(p);
    return eval_mixed_cmp((u >= 2u && u < 6u) ? static_cast<scalar_cmp>(u ^ 6u) : p, x, f);
}

} // namespace v16::prim
