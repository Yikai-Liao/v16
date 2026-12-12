// SPDX-License-Identifier: MIT
#pragma once

// Single pure scalar evaluation authority for v16::prim constant folding and resume_boxed (D1/D20).
// Leaks zero Python, Highway, or OS headers.

#include <cmath>
#include <cstdint>
#include "substrate/abi.hpp"

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace v16::prim {

struct prim_node;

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

[[nodiscard]] scalar_eval_res eval_f64_libm(scalar_op op, double a, double b = 0.0) noexcept;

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
template <typename F>
[[nodiscard]] inline F floordiv_fp_nonzero(F a, F b) noexcept {
    if (std::isnan(a) || std::isnan(b)) [[unlikely]] return a + b;
    const F mod = std::fmod(a, b);
    F       div = (a - mod) / b;
    if (mod != F{0} && ((b < F{0}) != (mod < F{0}))) div -= F{1};
    if (div == F{0}) return std::copysign(F{0}, a / b);
    const F fd = std::floor(div);
    return (div - fd > F{0.5}) ? (fd + F{1}) : fd;
}
template <typename F>
[[nodiscard]] inline F mod_fp_nonzero(F a, F b) noexcept {
    if (std::isnan(a) || std::isnan(b)) [[unlikely]] return a + b;
    const F mod = std::fmod(a, b);
    if (mod == F{0}) return std::copysign(F{0}, b);
    return (!std::isnan(mod) && ((b < F{0}) != (mod < F{0}))) ? (mod + b) : mod;
}
[[nodiscard]] inline double floordiv_f64_nonzero(double a, double b) noexcept {
    return floordiv_fp_nonzero(a, b);
}
[[nodiscard]] inline double mod_f64_nonzero(double a, double b) noexcept {
    return mod_fp_nonzero(a, b);
}
[[nodiscard]] double cpython_hypot(double x, double y) noexcept;
[[nodiscard]] constexpr bool try_i64_to_f64_exact(int64_t x, double& f) noexcept {
    return x >= -MAX_EXACT_F64_INT && x <= MAX_EXACT_F64_INT && (f = static_cast<double>(x), true);
}
[[nodiscard]] constexpr scalar_eval_res eval_scalar_prim(scalar_op    op,
                                                         v16_val_slot lhs,
                                                         v16_val_slot rhs = {}) noexcept {
    using enum scalar_op;
    using enum scalar_status;
    auto ok_i = [](int64_t v) constexpr noexcept -> scalar_eval_res { return {ok, {.i64 = v}}; };
    auto ok_f = [](double v) constexpr noexcept -> scalar_eval_res { return {ok, {.f64 = v}}; };
    auto err  = [](scalar_status s) constexpr noexcept -> scalar_eval_res { return {s, {}}; };
    int64_t r  = 0;
    double  ef = 0.0;
    switch (op) {
        case i64_add:
            return __builtin_add_overflow(lhs.i64, rhs.i64, &r) ? err(overflow) : ok_i(r);
        case i64_sub:
            return __builtin_sub_overflow(lhs.i64, rhs.i64, &r) ? err(overflow) : ok_i(r);
        case i64_mul:
            return __builtin_mul_overflow(lhs.i64, rhs.i64, &r) ? err(overflow) : ok_i(r);
        case i64_neg: return lhs.i64 == INT64_MIN ? err(overflow) : ok_i(-lhs.i64);
        case i64_abs:
            return lhs.i64 == INT64_MIN ? err(overflow) : ok_i(lhs.i64 < 0 ? -lhs.i64 : lhs.i64);
        case i64_floordiv:
            return rhs.i64 == 0 ? err(zero_div)
                                : ((lhs.i64 == INT64_MIN && rhs.i64 == -1)
                                       ? err(overflow)
                                       : ok_i(floordiv_i64_nonzero(lhs.i64, rhs.i64)));
        case i64_mod: return rhs.i64 == 0 ? err(zero_div) : ok_i(mod_i64_nonzero(lhs.i64, rhs.i64));
        case i64_lshift: {
            if (rhs.i64 < 0) return err(domain_err);
            if (rhs.i64 >= 64) return lhs.i64 == 0 ? ok_i(0) : err(overflow);
            const auto sh = static_cast<uint32_t>(rhs.i64);
            const auto s  = static_cast<int64_t>(static_cast<uint64_t>(lhs.i64) << sh);
            return (sh != 0u && (s >> sh) != lhs.i64) ? err(overflow) : ok_i(s);
        }
        case i64_rshift:
            return rhs.i64 < 0
                       ? err(domain_err)
                       : ok_i(rhs.i64 >= 64 ? (lhs.i64 < 0 ? -1 : 0) : (lhs.i64 >> rhs.i64));
        case i64_bit_and:
            return ok_i(static_cast<int64_t>(static_cast<uint64_t>(lhs.i64) &
                                             static_cast<uint64_t>(rhs.i64)));
        case i64_bit_or:
            return ok_i(static_cast<int64_t>(static_cast<uint64_t>(lhs.i64) |
                                             static_cast<uint64_t>(rhs.i64)));
        case i64_bit_xor:
            return ok_i(static_cast<int64_t>(static_cast<uint64_t>(lhs.i64) ^
                                             static_cast<uint64_t>(rhs.i64)));
        case i64_bit_not: return ok_i(static_cast<int64_t>(~static_cast<uint64_t>(lhs.i64)));
        case f64_add:     return ok_f(lhs.f64 + rhs.f64);
        case f64_sub:     return ok_f(lhs.f64 - rhs.f64);
        case f64_mul:     return ok_f(lhs.f64 * rhs.f64);
        case f64_truediv: return rhs.f64 == 0.0 ? err(zero_div) : ok_f(lhs.f64 / rhs.f64);
        case f64_floordiv:
        case f64_mod:
        case f64_hypot: return eval_f64_libm(op, lhs.f64, rhs.f64);
        case f64_neg:   return ok_f(-lhs.f64);
        case f64_abs:   return ok_f(__builtin_fabs(lhs.f64));
        case f64_sqrt:
        case floor_f64_to_i64:
        case ceil_f64_to_i64:  return eval_f64_libm(op, lhs.f64);
        case int_to_f64_ieee:  return ok_f(static_cast<double>(lhs.i64));
        case i64_to_f64_exact: return try_i64_to_f64_exact(lhs.i64, ef) ? ok_f(ef) : err(overflow);
    }
    return err(domain_err);
}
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
[[nodiscard]] bool eval_prim_scalar_node(const prim_node& n, v16_val_slot lhs, v16_val_slot rhs,
                                         v16_val_slot& out, bool fp_divmod = true) noexcept;
[[nodiscard]] bool eval_prim_scalar_cmp(const prim_node& n, v16_val_slot lhs, v16_val_slot rhs,
                                        v16_val_slot& out, bool obj_eq = false) noexcept;

} // namespace v16::prim
