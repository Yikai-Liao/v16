// SPDX-License-Identifier: MIT
#include "substrate/prim/scalar_eval.hpp"
#include <cmath>
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace v16::prim {
namespace {

inline constexpr double  MIN_I64_F64 = -9223372036854775808.0, TOP_I64_F64 = 9223372036854775808.0;
inline constexpr uint8_t ORD_PRED_MASK[6] = {2u, 5u, 1u, 3u, 4u, 6u};

constexpr scalar_eval_res ok_i64(int64_t v) noexcept { return {scalar_status::ok, {.i64 = v}}; }
constexpr scalar_eval_res ok_f64(double v) noexcept { return {scalar_status::ok, {.f64 = v}}; }
constexpr scalar_eval_res fail(scalar_status s) noexcept { return {s, {}}; }

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

double borges_hypot(double x, double y, double p0, double p1, double s) noexcept {
    const double h  = std::sqrt(s), hi = p0 >= p1 ? p0 : p1, lo = p0 >= p1 ? p1 : p0;
    const double rm = std::fma(-h, h, s) +
                      (((hi - s) + lo) + (std::fma(x, x, -p0) + std::fma(y, y, -p1)));
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const double r = vrsqrted_f64(s);
    return std::fma(rm, 0.5 * (r * vrsqrtsd_f64(s * r, r)), h);
#else
    return h + rm / (2.0 * h);
#endif
}

double hypot_scaled(double x, double y) noexcept {
    const double ax = std::fabs(x), ay = std::fabs(y);
    double       hi = ax > ay ? ax : ay, lo = ax > ay ? ay : ax, prefix = 1.0;
    if (std::isinf(ax) || std::isinf(ay)) return std::isinf(ax) ? ax : ay;
    if (std::isnan(ax) || std::isnan(ay)) return __builtin_nan("");
    if (hi == 0.0) return 0.0;
    int e = 0;
    (void)std::frexp(hi, &e);
    if (e < -1023) hi /= 0x1p-1022, lo /= 0x1p-1022, prefix = 0x1p-1022, (void)std::frexp(hi, &e);
    const double sc = std::ldexp(1.0, -e), u0 = hi * sc, u1 = lo * sc;
    return prefix * (borges_hypot(u0, u1, u0 * u0, u1 * u1, u0 * u0 + u1 * u1) / sc);
}

} // namespace

double cpython_hypot(double x, double y) noexcept {
    const double p0 = x * x, p1 = y * y, s = p0 + p1;
    return (s >= 0x1p-500 && s <= 0x1p+500) ? borges_hypot(x, y, p0, p1, s) : hypot_scaled(x, y);
}

scalar_eval_res eval_scalar_prim(scalar_op op, v16_val_slot lhs, v16_val_slot rhs) noexcept {
    using enum scalar_op;
    using enum scalar_status;
    int64_t        a = lhs.i64, b = rhs.i64, r = 0;
    const uint64_t ua = static_cast<uint64_t>(a), ub = static_cast<uint64_t>(b);
    double         fa = lhs.f64, fb = rhs.f64, ef = 0.0;
    switch (op) {
        case i64_add: return __builtin_add_overflow(a, b, &r) ? fail(overflow) : ok_i64(r);
        case i64_sub: return __builtin_sub_overflow(a, b, &r) ? fail(overflow) : ok_i64(r);
        case i64_mul: return __builtin_mul_overflow(a, b, &r) ? fail(overflow) : ok_i64(r);
        case i64_neg: return a == INT64_MIN ? fail(overflow) : ok_i64(-a);
        case i64_abs: return a == INT64_MIN ? fail(overflow) : ok_i64(a < 0 ? -a : a);
        case i64_floordiv:
        case i64_mod: {
            if (b == 0) return fail(zero_div);
            if (b == -1 && op == i64_mod) return ok_i64(0);
            if (b == -1) return a == INT64_MIN ? fail(overflow) : ok_i64(-a);
            const int64_t rem = a % b, adj = (rem != 0 && ((rem < 0) != (b < 0)));
            return ok_i64(op == i64_mod ? (rem + (adj ? b : 0)) : (a / b - adj));
        }
        case i64_lshift: {
            if (b < 0) return fail(domain_err);
            if (b >= 64) return a == 0 ? ok_i64(0) : fail(overflow);
            const auto sh = static_cast<uint32_t>(b);
            const auto s  = static_cast<int64_t>(ua << sh);
            return (sh != 0u && (s >> sh) != a) ? fail(overflow) : ok_i64(s);
        }
        case i64_rshift:
            return b < 0 ? fail(domain_err) : ok_i64(b >= 64 ? (a < 0 ? -1 : 0) : (a >> b));
        case i64_bit_and: return ok_i64(static_cast<int64_t>(ua & ub));
        case i64_bit_or:  return ok_i64(static_cast<int64_t>(ua | ub));
        case i64_bit_xor: return ok_i64(static_cast<int64_t>(ua ^ ub));
        case i64_bit_not: return ok_i64(static_cast<int64_t>(~ua));
        case f64_add:     return ok_f64(fa + fb);
        case f64_sub:     return ok_f64(fa - fb);
        case f64_mul:     return ok_f64(fa * fb);
        case f64_truediv: return fb == 0.0 ? fail(zero_div) : ok_f64(fa / fb);
        case f64_floordiv:
        case f64_mod: {
            if (fb == 0.0) return fail(zero_div);
            if (std::isnan(fa) || std::isnan(fb)) return ok_f64(fa + fb);
            double mod = std::fmod(fa, fb), div = (fa - mod) / fb;
            if (mod == 0.0) mod = std::copysign(0.0, fb);
            else if (!std::isnan(mod) && ((fb < 0.0) != (mod < 0.0))) mod += fb, div -= 1.0;
            if (op == f64_mod) return ok_f64(mod);
            const double fd = std::floor(div);
            return ok_f64(div == 0.0 ? std::copysign(0.0, fa / fb)
                                     : (div - fd > 0.5 ? fd + 1.0 : fd));
        }
        case f64_neg:          return ok_f64(-fa);
        case f64_abs:          return ok_f64(std::fabs(fa));
        case f64_sqrt:         return fa < 0.0 ? fail(domain_err) : ok_f64(std::sqrt(fa));
        case f64_hypot:        return ok_f64(cpython_hypot(fa, fb));
        case int_to_f64_ieee:  return ok_f64(static_cast<double>(a));
        case i64_to_f64_exact: return try_i64_to_f64_exact(a, ef) ? ok_f64(ef) : fail(overflow);
        case floor_f64_to_i64:
        case ceil_f64_to_i64: {
            if (!std::isfinite(fa)) return fail(domain_err);
            const double fv = (op == ceil_f64_to_i64) ? std::ceil(fa) : std::floor(fa);
            return (fv < MIN_I64_F64 || fv >= TOP_I64_F64) ? fail(overflow)
                                                               : ok_i64(static_cast<int64_t>(fv));
        }
    }
    return fail(domain_err);
}

bool eval_mixed_cmp(scalar_cmp pred, int64_t x, double f) noexcept {
    const auto i = static_cast<uint8_t>(pred);
    if (std::isnan(f) || i >= 6u) return std::isnan(f) && pred == scalar_cmp::ne;
    int ord = (f < MIN_I64_F64) ? 1 : -1;
    if (f >= MIN_I64_F64 && f < TOP_I64_F64) {
        const double  fl  = std::floor(f);
        const int64_t cut = static_cast<int64_t>(fl);
        ord               = (x != cut) ? ((x < cut) ? -1 : 1) : ((f == fl) ? 0 : -1);
    }
    return ((ORD_PRED_MASK[i] >> static_cast<uint32_t>(ord + 1)) & 1u) != 0u;
}

} // namespace v16::prim
