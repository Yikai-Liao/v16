// SPDX-License-Identifier: MIT
#pragma once

// Single pure scalar evaluation authority for v16::prim constant folding and resume_boxed.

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
    i64_add,
    i64_sub,
    i64_mul,
    i64_neg,
    i64_abs,
    i64_floordiv,
    i64_mod,
    i64_lshift,
    i64_rshift,
    i64_bit_and,
    i64_bit_or,
    i64_bit_xor,
    i64_bit_not,
    f64_add,
    f64_sub,
    f64_mul,
    f64_truediv,
    f64_floordiv,
    f64_mod,
    f64_neg,
    f64_abs,
    f64_sqrt,
    f64_hypot,
    int_to_f64_ieee,
    i64_to_f64_exact,
    floor_f64_to_i64,
    ceil_f64_to_i64
};
struct scalar_eval_res {
    scalar_status status = scalar_status::ok;
    v16_val_slot  val{};
};

[[nodiscard]] scalar_eval_res eval_f64_libm(scalar_op op, double a, double b = 0.0) noexcept;
[[nodiscard]] double          cpython_hypot(double x, double y) noexcept;

[[nodiscard]] constexpr int64_t floordiv_i64_nonzero(int64_t a, int64_t b) noexcept {
    if (b == -1) return (a == INT64_MIN) ? 0 : -a;
    int64_t       q = a / b;
    const int64_t r = a % b;
    return (r != 0 && ((r ^ b) < 0)) ? (q - 1) : q;
}
[[nodiscard]] constexpr int64_t mod_i64_nonzero(int64_t a, int64_t b) noexcept {
    if (b == -1) return 0;
    const int64_t r = a % b;
    return (r != 0 && ((r ^ b) < 0)) ? (r + b) : r;
}

template<typename F>
[[nodiscard]] inline F floordiv_fp_nonzero(F a, F b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return a + b;
    const F m = std::fmod(a, b);
    F       d = (a - m) / b;
    if (m != F{0} && ((b < F{0}) != (m < F{0}))) d -= F{1};
    if (d == F{0}) return std::copysign(F{0}, a / b);
    const F fd = std::floor(d);
    return (d - fd > F{0.5}) ? (fd + F{1}) : fd;
}
template<typename F>
[[nodiscard]] inline F mod_fp_nonzero(F a, F b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return a + b;
    const F m = std::fmod(a, b);
    if (m == F{0}) return std::copysign(F{0}, b);
    return (!std::isnan(m) && ((b < F{0}) != (m < F{0}))) ? (m + b) : m;
}
[[nodiscard]] inline double floordiv_f64_nonzero(double a, double b) noexcept {
    return floordiv_fp_nonzero(a, b);
}
[[nodiscard]] inline double mod_f64_nonzero(double a, double b) noexcept {
    return mod_fp_nonzero(a, b);
}

[[nodiscard]] constexpr bool try_i64_to_f64_exact(int64_t x, double& f) noexcept {
    return x >= -MAX_EXACT_F64_INT && x <= MAX_EXACT_F64_INT && (f = static_cast<double>(x), true);
}

/// Evaluate one pure scalar primitive without Python runtime state.
[[nodiscard]] constexpr scalar_eval_res eval_scalar_prim(
    scalar_op op, v16_val_slot l, v16_val_slot r = {}
) noexcept {
    using enum scalar_op;
    using enum scalar_status;
    auto    oki = [](int64_t v) constexpr noexcept -> scalar_eval_res { return {ok, {.i64 = v}}; };
    auto    okf = [](double v) constexpr noexcept -> scalar_eval_res { return {ok, {.f64 = v}}; };
    auto    err = [](scalar_status s) constexpr noexcept -> scalar_eval_res { return {s, {}}; };
    int64_t q   = 0;
    double  ef  = 0.0;
    switch (op) {
    case i64_add: return __builtin_add_overflow(l.i64, r.i64, &q) ? err(overflow) : oki(q);
    case i64_sub: return __builtin_sub_overflow(l.i64, r.i64, &q) ? err(overflow) : oki(q);
    case i64_mul: return __builtin_mul_overflow(l.i64, r.i64, &q) ? err(overflow) : oki(q);
    case i64_neg: return l.i64 == INT64_MIN ? err(overflow) : oki(-l.i64);
    case i64_abs: return l.i64 == INT64_MIN ? err(overflow) : oki(l.i64 < 0 ? -l.i64 : l.i64);
    case i64_floordiv:
        if (r.i64 == 0) return err(zero_div);
        return (l.i64 == INT64_MIN && r.i64 == -1) ? err(overflow) :
                                                     oki(floordiv_i64_nonzero(l.i64, r.i64));
    case i64_mod: return r.i64 == 0 ? err(zero_div) : oki(mod_i64_nonzero(l.i64, r.i64));
    case i64_lshift: {
        if (r.i64 < 0) return err(domain_err);
        if (r.i64 >= 64) return l.i64 == 0 ? oki(0) : err(overflow);
        const auto sh = uint32_t(r.i64);
        const auto s  = int64_t(uint64_t(l.i64) << sh);
        return (sh != 0u && (s >> sh) != l.i64) ? err(overflow) : oki(s);
    }
    case i64_rshift:
        return r.i64 < 0 ? err(domain_err) :
                           oki(r.i64 >= 64 ? (l.i64 < 0 ? -1 : 0) : (l.i64 >> r.i64));
    case i64_bit_and: return oki(int64_t(uint64_t(l.i64) & uint64_t(r.i64)));
    case i64_bit_or: return oki(int64_t(uint64_t(l.i64) | uint64_t(r.i64)));
    case i64_bit_xor: return oki(int64_t(uint64_t(l.i64) ^ uint64_t(r.i64)));
    case i64_bit_not: return oki(int64_t(~uint64_t(l.i64)));
    case f64_add: return okf(l.f64 + r.f64);
    case f64_sub: return okf(l.f64 - r.f64);
    case f64_mul: return okf(l.f64 * r.f64);
    case f64_truediv: return r.f64 == 0.0 ? err(zero_div) : okf(l.f64 / r.f64);
    case f64_floordiv:
    case f64_mod:
    case f64_hypot: return eval_f64_libm(op, l.f64, r.f64);
    case f64_neg: return okf(-l.f64);
    case f64_abs: return okf(__builtin_fabs(l.f64));
    case f64_sqrt:
    case floor_f64_to_i64:
    case ceil_f64_to_i64: return eval_f64_libm(op, l.f64);
    case int_to_f64_ieee: return okf(static_cast<double>(l.i64));
    case i64_to_f64_exact: return try_i64_to_f64_exact(l.i64, ef) ? okf(ef) : err(overflow);
    }
    return err(domain_err);
}

[[nodiscard]] inline scalar_eval_res floor_f64_to_i64(double x) noexcept {
    return eval_scalar_prim(scalar_op::floor_f64_to_i64, {.f64 = x});
}
[[nodiscard]] inline scalar_eval_res ceil_f64_to_i64(double x) noexcept {
    return eval_scalar_prim(scalar_op::ceil_f64_to_i64, {.f64 = x});
}
[[nodiscard]] bool        eval_mixed_cmp(scalar_cmp pred, int64_t lhs_i64, double rhs_f64) noexcept;
[[nodiscard]] inline bool eval_mixed_cmp_f64_i64(scalar_cmp p, double f, int64_t x) noexcept {
    const auto u = uint8_t(p);
    return eval_mixed_cmp((u >= 2u && u < 6u) ? scalar_cmp(u ^ 6u) : p, x, f);
}
[[nodiscard]] bool eval_prim_scalar_node(
    const prim_node& n, v16_val_slot l, v16_val_slot r, v16_val_slot& out, bool fp_divmod = true
) noexcept;
[[nodiscard]] bool eval_prim_scalar_cmp(
    const prim_node& n, v16_val_slot l, v16_val_slot r, v16_val_slot& out, bool obj_eq = false
) noexcept;

}   // namespace v16::prim
