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
        return std::bit_cast<float>(static_cast<uint32_t>(s.u64));
    else if constexpr (std::same_as<T, double>)
        return s.f64;
    else if constexpr (std::is_signed_v<T>)
        return static_cast<T>(s.i64);
    else
        return static_cast<T>(s.u64);
}

template<scalar_val T>
[[nodiscard]] v16_val_slot make_slot(T v) noexcept {
    v16_val_slot s{};
    if constexpr (std::same_as<T, bool>)
        s.u64 = v ? 1ULL : 0ULL;
    else if constexpr (std::same_as<T, float>)
        s.u64 = static_cast<uint64_t>(std::bit_cast<uint32_t>(v));
    else if constexpr (std::same_as<T, double>)
        s.f64 = v;
    else if constexpr (std::is_signed_v<T>)
        s.i64 = static_cast<int64_t>(v);
    else
        s.u64 = static_cast<uint64_t>(v);
    return s;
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
    const double f1 = pe0 + pe1, f2 = se0 + se1;
    const double h  = std::sqrt((f2 + f1) + (cs2 - 1.0));
    const double sq = -(h * h), sqe = -std::fma(h, h, sq);
    const double nc = cs2 + sq, nse = sq + (cs2 - nc);
    return pfx * ((h + ((nc - 1.0) + ((f1 + sqe) + (f2 + nse))) / (h + h)) / sc);
}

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

scalar_eval_res eval_f64_libm(scalar_op op, double a, double b) noexcept {
    using enum scalar_op;
    using enum scalar_status;
    if (op == f64_hypot) return {ok, {.f64 = cpython_hypot(a, b)}};
    if (op == f64_floordiv || op == f64_mod) {
        if (b == 0.0) return {zero_div, {}};
        return {
            ok, {.f64 = (op == f64_floordiv) ? floordiv_f64_nonzero(a, b) : mod_f64_nonzero(a, b)}
        };
    }
    if (op == f64_sqrt)
        return a < 0.0 ? scalar_eval_res{domain_err, {}} :
                         scalar_eval_res{ok, {.f64 = std::sqrt(a)}};
    if ((op != floor_f64_to_i64 && op != ceil_f64_to_i64) || !std::isfinite(a))
        return {domain_err, {}};
    const double fv = (op == ceil_f64_to_i64) ? std::ceil(a) : std::floor(a);
    return (fv < MIN_I64_F64 || fv >= TOP_I64_F64) ?
               scalar_eval_res{overflow, {}} :
               scalar_eval_res{ok, {.i64 = static_cast<int64_t>(fv)}};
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

bool eval_prim_scalar_node(
    const prim_node& n, v16_val_slot lhs, v16_val_slot rhs, v16_val_slot& out, bool fp_divmod
) noexcept {
    const auto op = static_cast<prim_op>(n.op);
    if ((op != prim_op::unary && op != prim_op::binary && op != prim_op::divmod_floor)
        || !is_scalar_rep(n.rep))
        return false;
    const bool trap = static_cast<ovf_policy>(n.policy) == ovf_policy::deopt_on_ovf;
    return visit_scalar_rep(n.rep, [&]<typename T>(std::type_identity<T>) -> bool {
        const T a = read_slot<T>(lhs);
        if (op == prim_op::unary) {
            const auto k = static_cast<unary_kind>(n.subop);
            if constexpr (std::same_as<T, bool>) {
                return k == unary_kind::bit_not && (out = make_slot<bool>(!a), true);
            } else if constexpr (std::same_as<T, double>) {
                if (k != unary_kind::neg && k != unary_kind::abs && k != unary_kind::sqrt)
                    return false;
                const auto sop = (k == unary_kind::neg) ? scalar_op::f64_neg :
                                 (k == unary_kind::abs) ? scalar_op::f64_abs :
                                                          scalar_op::f64_sqrt;
                const auto r   = eval_scalar_prim(sop, lhs);
                return r.status == scalar_status::ok && (out = r.val, true);
            } else if constexpr (std::same_as<T, float>) {
                if (k == unary_kind::neg) return (out = make_slot<float>(-a), true);
                if (k == unary_kind::abs) return (out = make_slot<float>(std::abs(a)), true);
                if (k == unary_kind::sqrt && !(a < 0.0f))
                    return (out = make_slot<float>(std::sqrt(a)), true);
                return false;
            } else if constexpr (std::is_signed_v<T>) {
                using U       = std::make_unsigned_t<T>;
                const auto sa = make_slot<int64_t>(a);
                if (k == unary_kind::bit_not) {
                    const auto r = eval_scalar_prim(scalar_op::i64_bit_not, sa);
                    return (out = make_slot<T>(static_cast<T>(static_cast<U>(r.val.i64))), true);
                }
                if (k != unary_kind::neg && k != unary_kind::abs) return false;
                const auto sop = (k == unary_kind::neg) ? scalar_op::i64_neg : scalar_op::i64_abs;
                const auto r   = eval_scalar_prim(sop, sa);
                if (r.status != scalar_status::ok || r.val.i64 > std::numeric_limits<T>::max())
                    return !trap && (out = make_slot<T>(a), true);
                return (out = make_slot<T>(static_cast<T>(r.val.i64)), true);
            } else {
                return k == unary_kind::bit_not && (out = make_slot<T>(static_cast<T>(~a)), true);
            }
        }
        const T b = read_slot<T>(rhs);
        if (op == prim_op::divmod_floor) {
            const bool is_div = static_cast<divmod_kind>(n.subop) == divmod_kind::floor_div;
            if constexpr (std::same_as<T, bool>) {
                return false;
            } else if constexpr (std::same_as<T, double>) {
                if (!fp_divmod) return false;
                const auto sop = is_div ? scalar_op::f64_floordiv : scalar_op::f64_mod;
                const auto r   = eval_scalar_prim(sop, lhs, rhs);
                return r.status == scalar_status::ok && (out = r.val, true);
            } else if constexpr (std::same_as<T, float>) {
                if (!fp_divmod || b == 0.0f) return false;
                out = make_slot<float>(is_div ? floordiv_fp_nonzero(a, b) : mod_fp_nonzero(a, b));
                return true;
            } else if constexpr (std::is_signed_v<T>) {
                if (b == T{0} || (a == std::numeric_limits<T>::min() && b == T{-1})) return false;
                const auto sop = is_div ? scalar_op::i64_floordiv : scalar_op::i64_mod;
                const auto r = eval_scalar_prim(sop, make_slot<int64_t>(a), make_slot<int64_t>(b));
                return (out = make_slot<T>(static_cast<T>(r.val.i64)), true);
            } else {
                if (b == T{0}) return false;
                out = make_slot<T>(is_div ? static_cast<T>(a / b) : static_cast<T>(a % b));
                return true;
            }
        }
        const auto k = static_cast<binary_kind>(n.subop);
        if constexpr (std::same_as<T, bool>) {
            if (k == binary_kind::bit_and) return (out = make_slot<bool>(a && b), true);
            if (k == binary_kind::bit_or) return (out = make_slot<bool>(a || b), true);
            if (k == binary_kind::bit_xor) return (out = make_slot<bool>(a != b), true);
            return false;
        } else if constexpr (std::same_as<T, double>) {
            if (k == binary_kind::div_ieee && b == 0.0
                && static_cast<ovf_policy>(n.policy) == ovf_policy::wrap)
                return (out = make_slot<double>(a / b), true);
            scalar_op sop = scalar_op::f64_add;
            if (k == binary_kind::add)
                sop = scalar_op::f64_add;
            else if (k == binary_kind::sub)
                sop = scalar_op::f64_sub;
            else if (k == binary_kind::mul)
                sop = scalar_op::f64_mul;
            else if (k == binary_kind::div_ieee)
                sop = scalar_op::f64_truediv;
            else
                return false;
            const auto r = eval_scalar_prim(sop, lhs, rhs);
            return r.status == scalar_status::ok && (out = r.val, true);
        } else if constexpr (std::same_as<T, float>) {
            if (k == binary_kind::add) return (out = make_slot<float>(a + b), true);
            if (k == binary_kind::sub) return (out = make_slot<float>(a - b), true);
            if (k == binary_kind::mul) return (out = make_slot<float>(a * b), true);
            if (k == binary_kind::div_ieee
                && (b != 0.0f || static_cast<ovf_policy>(n.policy) == ovf_policy::wrap))
                return (out = make_slot<float>(a / b), true);
            return false;
        } else if constexpr (std::is_signed_v<T>) {
            using U              = std::make_unsigned_t<T>;
            const U           ua = static_cast<U>(a), ub = static_cast<U>(b);
            const auto        sa = make_slot<int64_t>(a), sb = make_slot<int64_t>(b);
            constexpr int64_t LO = std::numeric_limits<T>::min();
            constexpr int64_t HI = std::numeric_limits<T>::max();
            if (k == binary_kind::add || k == binary_kind::sub || k == binary_kind::mul) {
                const auto sop = (k == binary_kind::add) ? scalar_op::i64_add :
                                 (k == binary_kind::sub) ? scalar_op::i64_sub :
                                                           scalar_op::i64_mul;
                const auto r   = eval_scalar_prim(sop, sa, sb);
                if (r.status == scalar_status::ok && r.val.i64 >= LO && r.val.i64 <= HI)
                    return (out = make_slot<T>(static_cast<T>(r.val.i64)), true);
                if (trap) return false;
                const U ur = (k == binary_kind::add) ? static_cast<U>(ua + ub) :
                             (k == binary_kind::sub) ? static_cast<U>(ua - ub) :
                                                       static_cast<U>(ua * ub);
                return (out = make_slot<T>(static_cast<T>(ur)), true);
            }
            if (k == binary_kind::bit_and || k == binary_kind::bit_or
                || k == binary_kind::bit_xor) {
                const auto sop = (k == binary_kind::bit_and) ? scalar_op::i64_bit_and :
                                 (k == binary_kind::bit_or)  ? scalar_op::i64_bit_or :
                                                               scalar_op::i64_bit_xor;
                const auto r   = eval_scalar_prim(sop, sa, sb);
                return (out = make_slot<T>(static_cast<T>(static_cast<U>(r.val.i64))), true);
            }
            if (k == binary_kind::shl && b >= T{0} && static_cast<size_t>(b) < sizeof(T) * 8u
                && !trap)
                return (out = make_slot<T>(static_cast<T>(ua << static_cast<unsigned>(b))), true);
            if (k == binary_kind::shr && b >= T{0} && static_cast<size_t>(b) < sizeof(T) * 8u)
                return (
                    out = make_slot<T>(
                        static_cast<T>(eval_scalar_prim(scalar_op::i64_rshift, sa, sb).val.i64)
                    ),
                    true
                );
            return false;
        } else {
            if (k == binary_kind::add) return (out = make_slot<T>(static_cast<T>(a + b)), true);
            if (k == binary_kind::sub) return (out = make_slot<T>(static_cast<T>(a - b)), true);
            if (k == binary_kind::mul) return (out = make_slot<T>(static_cast<T>(a * b)), true);
            if (k == binary_kind::bit_and) return (out = make_slot<T>(static_cast<T>(a & b)), true);
            if (k == binary_kind::bit_or) return (out = make_slot<T>(static_cast<T>(a | b)), true);
            if (k == binary_kind::bit_xor) return (out = make_slot<T>(static_cast<T>(a ^ b)), true);
            if (k == binary_kind::shl && static_cast<size_t>(b) < sizeof(T) * 8u)
                return (out = make_slot<T>(static_cast<T>(a << static_cast<unsigned>(b))), true);
            if (k == binary_kind::shr && static_cast<size_t>(b) < sizeof(T) * 8u)
                return (out = make_slot<T>(static_cast<T>(a >> static_cast<unsigned>(b))), true);
            return false;
        }
    });
}

bool eval_prim_scalar_cmp(
    const prim_node& n, v16_val_slot lhs, v16_val_slot rhs, v16_val_slot& out, bool obj_eq
) noexcept {
    if (static_cast<prim_op>(n.op) != prim_op::compare) return false;
    const auto in_rep = static_cast<val_rep>(n.policy);
    const auto pred   = static_cast<cmp_pred>(n.subop);
    if (obj_eq && in_rep == val_rep::obj_ref) {
        if (pred != cmp_pred::eq && pred != cmp_pred::ne) return false;
        const bool same = (lhs.obj_ref == rhs.obj_ref);
        return (out = make_slot<bool>(pred == cmp_pred::eq ? same : !same), true);
    }
    if (!is_scalar_rep(in_rep)) return false;
    return visit_scalar_rep(in_rep, [&]<typename T>(std::type_identity<T>) -> bool {
        const T a = read_slot<T>(lhs), b = read_slot<T>(rhs);
        bool    ans = false;
        if (pred == cmp_pred::eq)
            ans = (a == b);
        else if (pred == cmp_pred::ne)
            ans = (a != b);
        else if (pred == cmp_pred::lt)
            ans = (a < b);
        else if (pred == cmp_pred::le)
            ans = (a <= b);
        else if (pred == cmp_pred::gt)
            ans = (a > b);
        else if (pred == cmp_pred::ge)
            ans = (a >= b);
        else if constexpr (!std::floating_point<T> && !std::same_as<T, bool>) {
            using U    = std::make_unsigned_t<T>;
            const U ua = static_cast<U>(a), ub = static_cast<U>(b);
            if (pred == cmp_pred::ult)
                ans = (ua < ub);
            else if (pred == cmp_pred::ule)
                ans = (ua <= ub);
            else if (pred == cmp_pred::ugt)
                ans = (ua > ub);
            else if (pred == cmp_pred::uge)
                ans = (ua >= ub);
            else
                return false;
        } else {
            return false;
        }
        return (out = make_slot<bool>(ans), true);
    });
}

}   // namespace v16::prim
