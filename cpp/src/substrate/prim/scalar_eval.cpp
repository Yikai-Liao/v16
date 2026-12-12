// SPDX-License-Identifier: MIT
#include "substrate/prim/scalar_eval.hpp"
#include <limits>
#include "substrate/prim/ir.hpp"
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

namespace v16::prim {
namespace {

inline constexpr double  MIN_I64_F64 = -9223372036854775808.0, TOP_I64_F64 = 9223372036854775808.0;
inline constexpr uint8_t ORD_PRED_MASK[6] = {2u, 5u, 1u, 3u, 4u, 6u};

constexpr scalar_eval_res ok_i64(int64_t v) noexcept {
    return {scalar_status::ok, {.i64 = v}};
}
constexpr scalar_eval_res ok_f64(double v) noexcept {
    return {scalar_status::ok, {.f64 = v}};
}
constexpr scalar_eval_res fail(scalar_status s) noexcept {
    return {s, {}};
}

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

#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
double hypot_scaled(double x, double y) noexcept {
    const double ax = std::fabs(x), ay = std::fabs(y);
    double       hi = ax > ay ? ax : ay, lo = ax > ay ? ay : ax, prefix = 1.0;
    if (std::isinf(ax) || std::isinf(ay)) return std::isinf(ax) ? ax : ay;
    if (std::isnan(ax) || std::isnan(ay)) return __builtin_nan("");
    if (hi == 0.0) return 0.0;
    int e = 0;
    (void)std::frexp(hi, &e);
    if (e < -1023) {
        hi /= 0x1p-1022;
        lo /= 0x1p-1022;
        prefix = 0x1p-1022;
        (void)std::frexp(hi, &e);
    }
    const double sc = std::ldexp(1.0, -e), u0 = hi * sc, u1 = lo * sc;
    return prefix * (borges_hypot(u0, u1, u0 * u0, u1 * u1, u0 * u0 + u1 * u1) / sc);
}


template <scalar_val T>
[[nodiscard]] T read_slot(const v16_val_slot& s) noexcept {
    if constexpr (std::same_as<T, bool>) return (s.u64 & 1ULL) != 0ULL;
    else if constexpr (std::same_as<T, float>)
        return std::bit_cast<float>(static_cast<uint32_t>(s.u64));
    else if constexpr (std::same_as<T, double>) return s.f64;
    else if constexpr (std::is_signed_v<T>) return static_cast<T>(s.i64);
    else return static_cast<T>(s.u64);
}

template <scalar_val T>
[[nodiscard]] v16_val_slot make_slot(T v) noexcept {
    v16_val_slot s{};
    if constexpr (std::same_as<T, bool>) s.u64 = v ? 1ULL : 0ULL;
    else if constexpr (std::same_as<T, float>)
        s.u64 = static_cast<uint64_t>(std::bit_cast<uint32_t>(v));
    else if constexpr (std::same_as<T, double>) s.f64 = v;
    else if constexpr (std::is_signed_v<T>) s.i64 = static_cast<int64_t>(v);
    else s.u64 = static_cast<uint64_t>(v);
    return s;
}

} // namespace

double cpython_hypot(double x, double y) noexcept {
    const double p0 = x * x, p1 = y * y, s = p0 + p1;
    if (!(s >= 0x1p-500 && s <= 0x1p+500)) [[unlikely]] return hypot_scaled(x, y);
    return borges_hypot(x, y, p0, p1, s);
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
            return b == 0 ? fail(zero_div)
                          : ((a == INT64_MIN && b == -1) ? fail(overflow)
                                                         : ok_i64(floordiv_i64_nonzero(a, b)));
        case i64_mod: return b == 0 ? fail(zero_div) : ok_i64(mod_i64_nonzero(a, b));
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
            return fb == 0.0 ? fail(zero_div) : ok_f64(floordiv_f64_nonzero(fa, fb));
        case f64_mod:          return fb == 0.0 ? fail(zero_div) : ok_f64(mod_f64_nonzero(fa, fb));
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

bool eval_prim_scalar_node(const prim_node& n, v16_val_slot lhs, v16_val_slot rhs,
                           v16_val_slot& out, bool fp_divmod) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    if (!is_scalar_rep(n.rep)) return false;
    const bool trap = static_cast<ovf_policy>(n.policy) == ovf_policy::deopt_on_ovf;
    return visit_scalar_rep(n.rep, [&]<typename T>(std::type_identity<T>) -> bool {
        const T a = read_slot<T>(lhs);
        if (op == prim_op::unary) {
            const auto k = static_cast<unary_kind>(n.subop);
            if constexpr (std::same_as<T, bool>) {
                return k == unary_kind::bit_not && (out = make_slot<bool>(!a), true);
            } else if constexpr (std::floating_point<T>) {
                if (k == unary_kind::neg) out = make_slot<T>(-a);
                else if (k == unary_kind::abs) out = make_slot<T>(std::abs(a));
                else if (k == unary_kind::sqrt && !(std::signbit(a) && a != T{0}))
                    out = make_slot<T>(std::sqrt(a));
                else return false;
                return true;
            } else if constexpr (std::is_signed_v<T>) {
                using U        = std::make_unsigned_t<T>;
                const auto sa  = make_slot<int64_t>(a);
                if (k == unary_kind::bit_not) {
                    const auto r = eval_scalar_prim(scalar_op::i64_bit_not, sa);
                    out = make_slot<T>(static_cast<T>(static_cast<U>(r.val.i64)));
                    return true;
                }
                if (k != unary_kind::neg && k != unary_kind::abs) return false;
                const auto sop = (k == unary_kind::neg) ? scalar_op::i64_neg : scalar_op::i64_abs;
                const auto r   = eval_scalar_prim(sop, sa);
                if (r.status != scalar_status::ok ||
                    r.val.i64 > std::numeric_limits<T>::max()) {
                    if (trap) return false;
                    out = make_slot<T>(a);
                    return true;
                }
                out = make_slot<T>(static_cast<T>(r.val.i64));
                return true;
            } else {
                return k == unary_kind::bit_not &&
                       (out = make_slot<T>(static_cast<T>(~a)), true);
            }
        }
        const T b = read_slot<T>(rhs);
        if (op == prim_op::divmod_floor) {
            const bool is_div = static_cast<divmod_kind>(n.subop) == divmod_kind::floor_div;
            if constexpr (std::same_as<T, bool>) {
                return false;
            } else if constexpr (std::floating_point<T>) {
                if (!fp_divmod || b == T{0}) return false;
                out = make_slot<T>(is_div ? floordiv_fp_nonzero(a, b) : mod_fp_nonzero(a, b));
                return true;
            } else if constexpr (std::is_signed_v<T>) {
                if (b == T{0} || (a == std::numeric_limits<T>::min() && b == T{-1}))
                    return false;
                const auto sop = is_div ? scalar_op::i64_floordiv : scalar_op::i64_mod;
                const auto r   = eval_scalar_prim(sop, make_slot<int64_t>(a),
                                                  make_slot<int64_t>(b));
                out = make_slot<T>(static_cast<T>(r.val.i64));
                return true;
            } else {
                if (b == T{0}) return false;
                out = make_slot<T>(is_div ? static_cast<T>(a / b) : static_cast<T>(a % b));
                return true;
            }
        }
        if (op != prim_op::binary) return false;
        const auto k = static_cast<binary_kind>(n.subop);
        if constexpr (std::same_as<T, bool>) {
            if (k == binary_kind::bit_and) out = make_slot<bool>(a && b);
            else if (k == binary_kind::bit_or) out = make_slot<bool>(a || b);
            else if (k == binary_kind::bit_xor) out = make_slot<bool>(a != b);
            else return false;
            return true;
        } else if constexpr (std::floating_point<T>) {
            if (k == binary_kind::add) out = make_slot<T>(a + b);
            else if (k == binary_kind::sub) out = make_slot<T>(a - b);
            else if (k == binary_kind::mul) out = make_slot<T>(a * b);
            else if (k == binary_kind::div_ieee &&
                     (b != T{0} || static_cast<ovf_policy>(n.policy) == ovf_policy::wrap))
                out = make_slot<T>(a / b);
            else return false;
            return true;
        } else if constexpr (std::is_signed_v<T>) {
            using U              = std::make_unsigned_t<T>;
            const U ua           = static_cast<U>(a), ub = static_cast<U>(b);
            const auto sa        = make_slot<int64_t>(a);
            const auto sb        = make_slot<int64_t>(b);
            constexpr int64_t LO = std::numeric_limits<T>::min();
            constexpr int64_t HI = std::numeric_limits<T>::max();
            if (k == binary_kind::add || k == binary_kind::sub || k == binary_kind::mul) {
                const auto sop = (k == binary_kind::add)
                    ? scalar_op::i64_add
                    : (k == binary_kind::sub ? scalar_op::i64_sub : scalar_op::i64_mul);
                const auto r = eval_scalar_prim(sop, sa, sb);
                if (r.status != scalar_status::ok || r.val.i64 < LO || r.val.i64 > HI) {
                    if (trap) return false;
                    const U ur = (k == binary_kind::add)
                        ? static_cast<U>(ua + ub)
                        : (k == binary_kind::sub ? static_cast<U>(ua - ub)
                                                 : static_cast<U>(ua * ub));
                    out = make_slot<T>(static_cast<T>(ur));
                    return true;
                }
                out = make_slot<T>(static_cast<T>(r.val.i64));
                return true;
            }
            if (k == binary_kind::bit_and || k == binary_kind::bit_or ||
                k == binary_kind::bit_xor) {
                const auto sop = (k == binary_kind::bit_and)
                    ? scalar_op::i64_bit_and
                    : (k == binary_kind::bit_or ? scalar_op::i64_bit_or : scalar_op::i64_bit_xor);
                const auto r = eval_scalar_prim(sop, sa, sb);
                out = make_slot<T>(static_cast<T>(static_cast<U>(r.val.i64)));
                return true;
            }
            if (k == binary_kind::shl && b >= T{0} &&
                static_cast<size_t>(b) < sizeof(T) * 8u && !trap) {
                out = make_slot<T>(static_cast<T>(ua << static_cast<unsigned>(b)));
                return true;
            }
            if (k == binary_kind::shr && b >= T{0} && static_cast<size_t>(b) < sizeof(T) * 8u) {
                const auto r = eval_scalar_prim(scalar_op::i64_rshift, sa, sb);
                out = make_slot<T>(static_cast<T>(r.val.i64));
                return true;
            }
            return false;
        } else {
            if (k == binary_kind::add) out = make_slot<T>(static_cast<T>(a + b));
            else if (k == binary_kind::sub) out = make_slot<T>(static_cast<T>(a - b));
            else if (k == binary_kind::mul) out = make_slot<T>(static_cast<T>(a * b));
            else if (k == binary_kind::bit_and) out = make_slot<T>(static_cast<T>(a & b));
            else if (k == binary_kind::bit_or) out = make_slot<T>(static_cast<T>(a | b));
            else if (k == binary_kind::bit_xor) out = make_slot<T>(static_cast<T>(a ^ b));
            else if (k == binary_kind::shl && static_cast<size_t>(b) < sizeof(T) * 8u)
                out = make_slot<T>(static_cast<T>(a << static_cast<unsigned>(b)));
            else if (k == binary_kind::shr && static_cast<size_t>(b) < sizeof(T) * 8u)
                out = make_slot<T>(static_cast<T>(a >> static_cast<unsigned>(b)));
            else return false;
            return true;
        }
    });
}

bool eval_prim_scalar_cmp(const prim_node& n, v16_val_slot lhs, v16_val_slot rhs,
                          v16_val_slot& out, bool obj_eq) noexcept {
    if (static_cast<prim_op>(n.op) != prim_op::compare) return false;
    const auto in_rep = static_cast<val_rep>(n.policy);
    const auto pred   = static_cast<cmp_pred>(n.subop);
    if (obj_eq && in_rep == val_rep::obj_ref) {
        if (pred != cmp_pred::eq && pred != cmp_pred::ne) return false;
        const bool same = (lhs.obj_ref == rhs.obj_ref);
        out = make_slot<bool>(pred == cmp_pred::eq ? same : !same);
        return true;
    }
    if (!is_scalar_rep(in_rep)) return false;
    return visit_scalar_rep(in_rep, [&]<typename T>(std::type_identity<T>) -> bool {
        const T a   = read_slot<T>(lhs), b = read_slot<T>(rhs);
        bool    ans = false;
        if (pred == cmp_pred::eq) ans = (a == b);
        else if (pred == cmp_pred::ne) ans = (a != b);
        else if (pred == cmp_pred::lt) ans = (a < b);
        else if (pred == cmp_pred::le) ans = (a <= b);
        else if (pred == cmp_pred::gt) ans = (a > b);
        else if (pred == cmp_pred::ge) ans = (a >= b);
        else if constexpr (!std::floating_point<T> && !std::same_as<T, bool>) {
            using U    = std::make_unsigned_t<T>;
            const U ua = static_cast<U>(a), ub = static_cast<U>(b);
            if (pred == cmp_pred::ult) ans = (ua < ub);
            else if (pred == cmp_pred::ule) ans = (ua <= ub);
            else if (pred == cmp_pred::ugt) ans = (ua > ub);
            else if (pred == cmp_pred::uge) ans = (ua >= ub);
            else return false;
        } else {
            return false;
        }
        out = make_slot<bool>(ans);
        return true;
    });
}

} // namespace v16::prim
