// SPDX-License-Identifier: MIT
#include "substrate/prim/scalar_eval.hpp"

#include <bit>
#include <limits>

#include "substrate/prim/ir.hpp"
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace v16::prim {
namespace {

inline constexpr double  MIN_I64_F64 = -9223372036854775808.0, TOP_I64_F64 = 9223372036854775808.0;
inline constexpr uint8_t ORD_PRED_MASK[6] = {2u, 5u, 1u, 3u, 4u, 6u};

template<scalar_val T>
[[nodiscard]] T read_slot(const v16_val_slot& s) noexcept {
    if constexpr (std::same_as<T, bool>)
        return (s.u64 & 1ULL) != 0ULL;
    else if constexpr (std::same_as<T, float>)
        return std::bit_cast<float>(uint32_t(s.u64));
    else if constexpr (std::same_as<T, double>)
        return s.f64;
    else if constexpr (std::is_signed_v<T>)
        return static_cast<T>(s.i64);
    else
        return static_cast<T>(s.u64);
}

template<scalar_val T>
[[nodiscard]] v16_val_slot make_slot(T v) noexcept {
    if constexpr (std::same_as<T, bool>)
        return {.u64 = v ? 1ULL : 0ULL};
    else if constexpr (std::same_as<T, float>)
        return {.u64 = std::bit_cast<uint32_t>(v)};
    else if constexpr (std::same_as<T, double>)
        return {.f64 = v};
    else if constexpr (std::is_signed_v<T>)
        return {.i64 = static_cast<int64_t>(v)};
    else
        return {.u64 = static_cast<uint64_t>(v)};
}

template<scalar_val T>
[[nodiscard]] bool put_val(v16_val_slot& out, T v) noexcept {
    out = make_slot<T>(v);
    return true;
}

[[nodiscard]] bool put_res(v16_val_slot& out, scalar_eval_res r) noexcept {
    if (r.status != scalar_status::ok) return false;
    out = r.val;
    return true;
}

}   // namespace

#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#endif
static double hypot_vnorm_exact(double x, double y) noexcept {
    const double ax = std::fabs(x), ay = std::fabs(y);
    if (std::isinf(ax) || std::isinf(ay)) return 1.0 / 0.0;
    if (std::isnan(ax) || std::isnan(ay)) return std::numeric_limits<double>::quiet_NaN();
    double hi = ax > ay ? ax : ay, lo = ax > ay ? ay : ax, pfx = 1.0;
    if (hi == 0.0) return 0.0;
    int e = 0;
    (void)std::frexp(hi, &e);
    if (e < -1023) {
        hi *= 0x1p+1022;
        lo *= 0x1p+1022;
        pfx = 0x1p-1022;
        (void)std::frexp(hi, &e);
    }
    const double sc = std::ldexp(1.0, -e), u0 = hi * sc, u1 = lo * sc;
    const double p0 = u0 * u0, pe0 = std::fma(u0, u0, -p0);
    const double p1 = u1 * u1, pe1 = std::fma(u1, u1, -p1);
    const double cs1 = 1.0 + p0, se0 = p0 + (1.0 - cs1);
    const double cs2 = cs1 + p1, se1 = p1 + (cs1 - cs2);
    const double f1 = pe0 + pe1, f2 = se0 + se1, h = std::sqrt((f2 + f1) + (cs2 - 1.0));
    const double sq = -(h * h), sqe = -std::fma(h, h, sq), nc = cs2 + sq, nse = sq + (cs2 - nc);
    return pfx * ((h + ((nc - 1.0) + ((f1 + sqe) + (f2 + nse))) / (h + h)) / sc);
}

/// Evaluate IEEE-754 correctly rounded 2D Euclidean norm matching CPython math.hypot.
double cpython_hypot(double x, double y) noexcept {
    const double p0 = x * x, p1 = y * y, s = p0 + p1;
    if (!(s >= 0x1p-500 && s <= 0x1p+500)) [[unlikely]]
        return hypot_vnorm_exact(x, y);
    const double h = std::sqrt(s), hi = p0 >= p1 ? p0 : p1, lo = p0 >= p1 ? p1 : p0;
    const double rm
        = std::fma(-h, h, s) + (((hi - s) + lo) + (std::fma(x, x, -p0) + std::fma(y, y, -p1)));
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    const double r = vrsqrted_f64(s), d = rm * (r * vrsqrtsd_f64(s * r, r));
#else
    const double d = rm / h;
#endif
    const double y0 = std::fma(d, 0.5 - 0x1p-13, h), y1 = std::fma(d, 0.5 + 0x1p-13, h);
    return (y0 == y1) ? y0 : hypot_vnorm_exact(x, y);
}

/// Evaluate libm-backed binary64 scalar primitives (hypot, floordiv, mod, sqrt, floor/ceil).
scalar_eval_res eval_f64_libm(scalar_op op, double a, double b) noexcept {
    using enum scalar_op;
    using enum scalar_status;
    if (op == f64_hypot) return {ok, {.f64 = cpython_hypot(a, b)}};
    if (op == f64_floordiv || op == f64_mod) {
        if (b == 0.0) return {zero_div, {}};
        const double v = (op == f64_floordiv) ? floordiv_f64_nonzero(a, b) : mod_f64_nonzero(a, b);
        return {ok, {.f64 = v}};
    }
    if (op == f64_sqrt)
        return a < 0.0 ? scalar_eval_res{domain_err, {}} :
                         scalar_eval_res{ok, {.f64 = std::sqrt(a)}};
    if ((op != floor_f64_to_i64 && op != ceil_f64_to_i64) || !std::isfinite(a))
        return {domain_err, {}};
    const double fv = (op == ceil_f64_to_i64) ? std::ceil(a) : std::floor(a);
    if (fv < MIN_I64_F64 || fv >= TOP_I64_F64) return {overflow, {}};
    return {ok, {.i64 = static_cast<int64_t>(fv)}};
}

/// Evaluate exact mathematical order comparison between int64_t x and binary64 f.
bool eval_mixed_cmp(scalar_cmp pred, int64_t x, double f) noexcept {
    const auto i = uint8_t(pred);
    if (std::isnan(f) || i >= 6u) return std::isnan(f) && pred == scalar_cmp::ne;
    int ord = (f < MIN_I64_F64) ? 1 : -1;
    if (f >= MIN_I64_F64 && f < TOP_I64_F64) {
        const double  fl  = std::floor(f);
        const int64_t cut = static_cast<int64_t>(fl);
        ord               = (x != cut) ? ((x < cut) ? -1 : 1) : ((f == fl) ? 0 : -1);
    }
    return ((ORD_PRED_MASK[i] >> uint32_t(ord + 1)) & 1u) != 0u;
}

/// Constant-fold or step one scalar unary, binary, or divmod_floor PrimIR node.
bool eval_prim_scalar_node(
    const prim_node& n, v16_val_slot lhs, v16_val_slot rhs, v16_val_slot& out, bool fp_divmod
) noexcept {
    using enum unary_kind;
    using enum binary_kind;
    using enum scalar_op;
    const auto op   = prim_op(n.op);
    const bool wrap = ovf_policy(n.policy) == ovf_policy::wrap;
    const bool trap = ovf_policy(n.policy) == ovf_policy::deopt_on_ovf;
    if ((op != prim_op::unary && op != prim_op::binary && op != prim_op::divmod_floor)
        || !is_scalar_rep(n.rep))
        return false;
    return visit_scalar_rep(n.rep, [&]<typename T>(std::type_identity<T>) -> bool {
        const T a = read_slot<T>(lhs);
        if (op == prim_op::unary) {
            const auto k = unary_kind(n.subop);
            if constexpr (std::same_as<T, bool>) {
                return k == bit_not && put_val<bool>(out, !a);
            } else if constexpr (std::same_as<T, double>) {
                if (k == neg) return put_res(out, eval_scalar_prim(f64_neg, lhs));
                if (k == abs) return put_res(out, eval_scalar_prim(f64_abs, lhs));
                return k == sqrt && put_res(out, eval_scalar_prim(f64_sqrt, lhs));
            } else if constexpr (std::same_as<T, float>) {
                if (k == neg) return put_val<float>(out, -a);
                if (k == abs) return put_val<float>(out, std::abs(a));
                return k == sqrt && !(a < 0.0f) && put_val<float>(out, std::sqrt(a));
            } else if constexpr (std::is_signed_v<T>) {
                using U       = std::make_unsigned_t<T>;
                const auto sa = make_slot<int64_t>(a);
                if (k == bit_not)
                    return put_val<T>(out, T(U(eval_scalar_prim(i64_bit_not, sa).val.i64)));
                if (k != neg && k != abs) return false;
                const auto r = eval_scalar_prim(k == neg ? i64_neg : i64_abs, sa);
                if (r.status != scalar_status::ok || r.val.i64 > std::numeric_limits<T>::max())
                    return !trap && put_val<T>(out, a);
                return put_val<T>(out, static_cast<T>(r.val.i64));
            } else {
                return k == bit_not && put_val<T>(out, static_cast<T>(~a));
            }
        }
        const T b = read_slot<T>(rhs);
        if (op == prim_op::divmod_floor) {
            const bool dv = divmod_kind(n.subop) == divmod_kind::floor_div;
            if constexpr (std::same_as<T, bool>)
                return false;
            else if constexpr (std::same_as<T, double>)
                return fp_divmod
                       && put_res(out, eval_scalar_prim(dv ? f64_floordiv : f64_mod, lhs, rhs));
            else if constexpr (std::same_as<T, float>)
                return fp_divmod && b != 0.0f
                       && put_val<float>(
                           out, dv ? floordiv_fp_nonzero(a, b) : mod_fp_nonzero(a, b)
                       );
            else if constexpr (std::is_signed_v<T>) {
                if (b == T{0} || (a == std::numeric_limits<T>::min() && b == T{-1})) return false;
                const auto r = eval_scalar_prim(
                    dv ? i64_floordiv : i64_mod, make_slot<int64_t>(a), make_slot<int64_t>(b)
                );
                return put_val<T>(out, static_cast<T>(r.val.i64));
            } else {
                return b != T{0} && put_val<T>(out, static_cast<T>(dv ? (a / b) : (a % b)));
            }
        }
        const auto k = binary_kind(n.subop);
        if constexpr (std::same_as<T, bool>) {
            switch (k) {
            case bit_and: return put_val<bool>(out, a && b);
            case bit_or: return put_val<bool>(out, a || b);
            case bit_xor: return put_val<bool>(out, a != b);
            default: return false;
            }
        } else if constexpr (std::same_as<T, double>) {
            if (k == div_ieee && b == 0.0 && wrap) return put_val<double>(out, a / b);
            switch (k) {
            case add: return put_res(out, eval_scalar_prim(f64_add, lhs, rhs));
            case sub: return put_res(out, eval_scalar_prim(f64_sub, lhs, rhs));
            case mul: return put_res(out, eval_scalar_prim(f64_mul, lhs, rhs));
            case div_ieee: return put_res(out, eval_scalar_prim(f64_truediv, lhs, rhs));
            default: return false;
            }
        } else if constexpr (std::same_as<T, float>) {
            switch (k) {
            case add: return put_val<float>(out, a + b);
            case sub: return put_val<float>(out, a - b);
            case mul: return put_val<float>(out, a * b);
            case div_ieee: return (b != 0.0f || wrap) && put_val<float>(out, a / b);
            default: return false;
            }
        } else if constexpr (std::is_signed_v<T>) {
            using U              = std::make_unsigned_t<T>;
            const U           ua = static_cast<U>(a), ub = static_cast<U>(b);
            const auto        sa = make_slot<int64_t>(a), sb = make_slot<int64_t>(b);
            constexpr int64_t LO = std::numeric_limits<T>::min(),
                              HI = std::numeric_limits<T>::max();
            if (k == add || k == sub || k == mul) {
                const auto r
                    = eval_scalar_prim(k == add ? i64_add : (k == sub ? i64_sub : i64_mul), sa, sb);
                if (r.status == scalar_status::ok && r.val.i64 >= LO && r.val.i64 <= HI)
                    return put_val<T>(out, static_cast<T>(r.val.i64));
                if (trap) return false;
                const U ur = (k == add) ? U(ua + ub) : ((k == sub) ? U(ua - ub) : U(ua * ub));
                return put_val<T>(out, static_cast<T>(ur));
            }
            if (k == bit_and || k == bit_or || k == bit_xor) {
                const auto sop
                    = (k == bit_and) ? i64_bit_and : ((k == bit_or) ? i64_bit_or : i64_bit_xor);
                return put_val<T>(out, T(U(eval_scalar_prim(sop, sa, sb).val.i64)));
            }
            if (b < T{0} || size_t(b) >= sizeof(T) * 8u) return false;
            if (k == shl) return !trap && put_val<T>(out, T(ua << unsigned(b)));
            return k == shr && put_val<T>(out, T(eval_scalar_prim(i64_rshift, sa, sb).val.i64));
        } else {
            switch (k) {
            case add: return put_val<T>(out, T(a + b));
            case sub: return put_val<T>(out, T(a - b));
            case mul: return put_val<T>(out, T(a * b));
            case bit_and: return put_val<T>(out, T(a & b));
            case bit_or: return put_val<T>(out, T(a | b));
            case bit_xor: return put_val<T>(out, T(a ^ b));
            case shl: return size_t(b) < sizeof(T) * 8u && put_val<T>(out, T(a << unsigned(b)));
            case shr: return size_t(b) < sizeof(T) * 8u && put_val<T>(out, T(a >> unsigned(b)));
            default: return false;
            }
        }
    });
}

/// Evaluate one scalar or pointer-identity compare PrimIR node.
bool eval_prim_scalar_cmp(
    const prim_node& n, v16_val_slot lhs, v16_val_slot rhs, v16_val_slot& out, bool obj_eq
) noexcept {
    using enum cmp_pred;
    if (prim_op(n.op) != prim_op::compare) return false;
    const auto rep  = val_rep(n.policy);
    const auto pred = cmp_pred(n.subop);
    if (obj_eq && rep == val_rep::obj_ref) {
        if (pred != eq && pred != ne) return false;
        return put_val<bool>(out, (pred == eq) == (lhs.obj_ref == rhs.obj_ref));
    }
    if (!is_scalar_rep(rep)) return false;
    return visit_scalar_rep(rep, [&]<typename T>(std::type_identity<T>) -> bool {
        const T a = read_slot<T>(lhs), b = read_slot<T>(rhs);
        switch (pred) {
        case eq: return put_val<bool>(out, a == b);
        case ne: return put_val<bool>(out, a != b);
        case lt: return put_val<bool>(out, a < b);
        case le: return put_val<bool>(out, a <= b);
        case gt: return put_val<bool>(out, a > b);
        case ge: return put_val<bool>(out, a >= b);
        default:
            if constexpr (!std::floating_point<T> && !std::same_as<T, bool>) {
                using U    = std::make_unsigned_t<T>;
                const U ua = static_cast<U>(a), ub = static_cast<U>(b);
                if (pred == ult) return put_val<bool>(out, ua < ub);
                if (pred == ule) return put_val<bool>(out, ua <= ub);
                if (pred == ugt) return put_val<bool>(out, ua > ub);
                if (pred == uge) return put_val<bool>(out, ua >= ub);
            }
            return false;
        }
    });
}

}   // namespace v16::prim
