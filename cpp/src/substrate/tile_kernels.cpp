#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cpp/src/substrate/tile_kernels.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "substrate/hwy_stencils_gen.hpp"
#include "substrate/simd_witness.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__APPLE__)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#endif

HWY_BEFORE_NAMESPACE();
namespace v16::substrate::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

HWY_ATTR bool gather_typed_f64_impl(
    void* const* HWY_RESTRICT items, size_t type_off, uintptr_t expected_type,
    size_t val_off, double* HWY_RESTRICT dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const auto* p0 = static_cast<const char*>(items[i]);
        const auto* p1 = static_cast<const char*>(items[i + 1]);
        const auto* p2 = static_cast<const char*>(items[i + 2]);
        const auto* p3 = static_cast<const char*>(items[i + 3]);
        uintptr_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        std::memcpy(&t0, p0 + type_off, sizeof(uintptr_t));
        std::memcpy(&t1, p1 + type_off, sizeof(uintptr_t));
        std::memcpy(&t2, p2 + type_off, sizeof(uintptr_t));
        std::memcpy(&t3, p3 + type_off, sizeof(uintptr_t));
        if (HWY_UNLIKELY(((t0 ^ expected_type) | (t1 ^ expected_type) |
                          (t2 ^ expected_type) | (t3 ^ expected_type)) != 0)) {
            return false;
        }
        std::memcpy(dst + i, p0 + val_off, sizeof(double));
        std::memcpy(dst + i + 1, p1 + val_off, sizeof(double));
        std::memcpy(dst + i + 2, p2 + val_off, sizeof(double));
        std::memcpy(dst + i + 3, p3 + val_off, sizeof(double));
    }
    for (; i < n; ++i) {
        const auto* p = static_cast<const char*>(items[i]);
        uintptr_t t = 0;
        std::memcpy(&t, p + type_off, sizeof(uintptr_t));
        if (HWY_UNLIKELY(t != expected_type)) return false;
        std::memcpy(dst + i, p + val_off, sizeof(double));
    }
    return true;
}

HWY_ATTR void add_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Add(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = a[i] + b[i];
}
HWY_ATTR void sub_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Sub(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = a[i] - b[i];
}
HWY_ATTR void mul_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Mul(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = a[i] * b[i];
}
HWY_ATTR void div_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Div(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = a[i] / b[i];
}
HWY_ATTR void scale_bias_f64_impl(double* HWY_RESTRICT dst, const double* x, double scale, double bias, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d);
    const auto vs = hn::Set(d, scale), vb = hn::Set(d, bias); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::MulAdd(hn::LoadU(d, x + i), vs, vb), d, dst + i);
    for (; i < n; ++i) dst[i] = std::fma(x[i], scale, bias);
}
HWY_ATTR void fma_f64_impl(double* HWY_RESTRICT dst, const double* a, const double* b, const double* c, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), hn::LoadU(d, c + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = std::fma(a[i], b[i], c[i]);
}
HWY_ATTR void sqrt_f64_impl(double* HWY_RESTRICT dst, const double* a, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Sqrt(hn::LoadU(d, a + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = std::sqrt(a[i]);
}
HWY_ATTR void abs_f64_impl(double* HWY_RESTRICT dst, const double* a, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d); size_t i = 0;
    for (; i + L <= n; i += L) hn::StoreU(hn::Abs(hn::LoadU(d, a + i)), d, dst + i);
    for (; i < n; ++i) dst[i] = std::fabs(a[i]);
}
HWY_ATTR double sum_f64_impl(const double* HWY_RESTRICT a, size_t n) noexcept {
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d), s4 = L * 4;
    auto v0 = hn::Zero(d), v1 = hn::Zero(d), v2 = hn::Zero(d), v3 = hn::Zero(d); size_t i = 0;
    for (; i + s4 <= n; i += s4) {
        v0 = hn::Add(v0, hn::LoadU(d, a + i)); v1 = hn::Add(v1, hn::LoadU(d, a + i + L));
        v2 = hn::Add(v2, hn::LoadU(d, a + i + L * 2)); v3 = hn::Add(v3, hn::LoadU(d, a + i + L * 3));
    }
    v0 = hn::Add(hn::Add(v0, v1), hn::Add(v2, v3));
    for (; i + L <= n; i += L) v0 = hn::Add(v0, hn::LoadU(d, a + i));
    double s = hn::ReduceSum(d, v0);
    for (; i < n; ++i) s += a[i];
    return s;
}
HWY_ATTR double dot_f64_impl(const double* HWY_RESTRICT a, const double* HWY_RESTRICT b, size_t n) noexcept {
#if defined(__APPLE__) && defined(__aarch64__)
    if (n >= 4096 && n <= 0x40000000u) {
        return cblas_ddot(static_cast<int>(n), a, 1, b, 1);
    }
#endif
    const hn::ScalableTag<double> d; const size_t L = hn::Lanes(d), s4 = L * 4;
    auto v0 = hn::Zero(d), v1 = hn::Zero(d), v2 = hn::Zero(d), v3 = hn::Zero(d); size_t i = 0;
    for (; i + s4 <= n; i += s4) {
        v0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), v0);
        v1 = hn::MulAdd(hn::LoadU(d, a + i + L), hn::LoadU(d, b + i + L), v1);
        v2 = hn::MulAdd(hn::LoadU(d, a + i + L * 2), hn::LoadU(d, b + i + L * 2), v2);
        v3 = hn::MulAdd(hn::LoadU(d, a + i + L * 3), hn::LoadU(d, b + i + L * 3), v3);
    }
    v0 = hn::Add(hn::Add(v0, v1), hn::Add(v2, v3));
    for (; i + L <= n; i += L) v0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), v0);
    double s = hn::ReduceSum(d, v0);
    for (; i < n; ++i) s = std::fma(a[i], b[i], s);
    return s;
}

HWY_ATTR uint64_t reduce_or_vec_i64(hn::Vec<hn::ScalableTag<int64_t>> v) noexcept {
    const hn::ScalableTag<int64_t> d;
    const size_t L = hn::Lanes(d);
    alignas(64) int64_t lanes[64];
    hn::StoreU(v, d, lanes);
    uint64_t acc = 0;
    for (size_t k = 0; k < L; ++k) acc |= static_cast<uint64_t>(lanes[k]);
    return acc;
}

HWY_ATTR uint64_t sign_mag_or_i64_impl(const int64_t* HWY_RESTRICT a, size_t n) noexcept {
    const hn::ScalableTag<int64_t> d;
    const size_t L = hn::Lanes(d), s4 = L * 4;
    auto o0 = hn::Zero(d), o1 = hn::Zero(d), o2 = hn::Zero(d), o3 = hn::Zero(d);
    size_t i = 0;
    for (; i + s4 <= n; i += s4) {
        const auto x0 = hn::LoadU(d, a + i);
        const auto x1 = hn::LoadU(d, a + i + L);
        const auto x2 = hn::LoadU(d, a + i + L * 2);
        const auto x3 = hn::LoadU(d, a + i + L * 3);
        o0 = hn::Or(o0, hn::Xor(x0, hn::ShiftRight<63>(x0)));
        o1 = hn::Or(o1, hn::Xor(x1, hn::ShiftRight<63>(x1)));
        o2 = hn::Or(o2, hn::Xor(x2, hn::ShiftRight<63>(x2)));
        o3 = hn::Or(o3, hn::Xor(x3, hn::ShiftRight<63>(x3)));
    }
    o0 = hn::Or(hn::Or(o0, o1), hn::Or(o2, o3));
    for (; i + L <= n; i += L) {
        const auto x = hn::LoadU(d, a + i);
        o0 = hn::Or(o0, hn::Xor(x, hn::ShiftRight<63>(x)));
    }
    uint64_t acc = reduce_or_vec_i64(o0);
    for (; i < n; ++i) {
        const int64_t v = a[i];
        acc |= static_cast<uint64_t>(v ^ (v >> 63));
    }
    return acc;
}

HWY_ATTR bool sum_i64_checked_impl(const int64_t* HWY_RESTRICT a, size_t n, int64_t* out_sum) noexcept {
    if (!out_sum) return false;
    const hn::ScalableTag<int64_t> d;
    const size_t L = hn::Lanes(d), s4 = L * 4;
    int64_t total = 0;

    for (size_t off = 0; off < n; off += kL1TileElems) {
        const size_t m = std::min<size_t>(kL1TileElems, n - off);
        const int64_t* tile = a + off;

        // Single-pass L1-tile SIMD sum + simultaneous sign-magnitude OR witness:
        // If `tile_or < 2^52` (covering i16, i32, and i52), `1024 * 2^52 = 2^62 < INT64_MAX`,
        // proving the partial vector sum is mathematically overflow-free in any lane order.
        auto v0 = hn::Zero(d), v1 = hn::Zero(d), v2 = hn::Zero(d), v3 = hn::Zero(d);
        auto o0 = hn::Zero(d), o1 = hn::Zero(d), o2 = hn::Zero(d), o3 = hn::Zero(d);
        size_t i = 0;
        for (; i + s4 <= m; i += s4) {
            const auto x0 = hn::LoadU(d, tile + i);
            const auto x1 = hn::LoadU(d, tile + i + L);
            const auto x2 = hn::LoadU(d, tile + i + L * 2);
            const auto x3 = hn::LoadU(d, tile + i + L * 3);
            v0 = hn::Add(v0, x0); o0 = hn::Or(o0, hn::Xor(x0, hn::ShiftRight<63>(x0)));
            v1 = hn::Add(v1, x1); o1 = hn::Or(o1, hn::Xor(x1, hn::ShiftRight<63>(x1)));
            v2 = hn::Add(v2, x2); o2 = hn::Or(o2, hn::Xor(x2, hn::ShiftRight<63>(x2)));
            v3 = hn::Add(v3, x3); o3 = hn::Or(o3, hn::Xor(x3, hn::ShiftRight<63>(x3)));
        }
        v0 = hn::Add(hn::Add(v0, v1), hn::Add(v2, v3));
        o0 = hn::Or(hn::Or(o0, o1), hn::Or(o2, o3));
        for (; i + L <= m; i += L) {
            const auto x = hn::LoadU(d, tile + i);
            v0 = hn::Add(v0, x);
            o0 = hn::Or(o0, hn::Xor(x, hn::ShiftRight<63>(x)));
        }
        uint64_t tile_or = reduce_or_vec_i64(o0);
        uint64_t tail_sum = 0;
        for (; i < m; ++i) {
            const int64_t v = tile[i];
            tile_or |= static_cast<uint64_t>(v ^ (v >> 63));
            tail_sum += static_cast<uint64_t>(v);
        }

        if (HWY_LIKELY((tile_or >> 52) == 0)) {
            const int64_t tile_sum = hn::ReduceSum(d, v0) + static_cast<int64_t>(tail_sum);
            if (HWY_UNLIKELY(__builtin_add_overflow(total, tile_sum, &total))) return false;
        } else {
            for (size_t j = 0; j < m; ++j) {
                if (HWY_UNLIKELY(__builtin_add_overflow(total, tile[j], &total))) return false;
            }
        }
    }
    *out_sum = total;
    return true;
}

HWY_ATTR bool add_i64_checked_impl(
    int64_t* HWY_RESTRICT dst, const int64_t* a, const int64_t* b, size_t n) noexcept {
    const hn::ScalableTag<int64_t> d64;
    const size_t L64 = hn::Lanes(d64);

    for (size_t off = 0; off < n; off += kL1TileElems) {
        const size_t m = std::min<size_t>(kL1TileElems, n - off);
        const int64_t* ta = a + off;
        const int64_t* tb = b + off;
        int64_t* td = dst + off;
        const uint64_t om = sign_mag_or_i64_impl(ta, m) | sign_mag_or_i64_impl(tb, m);

#if HWY_TARGET != HWY_SCALAR
        if (om <= 0x3FFFULL) {
            // Exact i16 narrowing (|x| <= 16384 => |a+b| <= 32768 fits int16_t, 4x SIMD width).
            alignas(64) int16_t ba[kL1TileElems], bb[kL1TileElems], bd[kL1TileElems];
            for (size_t i = 0; i < m; ++i) {
                ba[i] = static_cast<int16_t>(ta[i]);
                bb[i] = static_cast<int16_t>(tb[i]);
            }
            const hn::ScalableTag<int16_t> d16;
            const size_t L16 = hn::Lanes(d16);
            size_t i = 0;
            for (; i + L16 <= m; i += L16) {
                hn::StoreU(hn::Add(hn::LoadU(d16, ba + i), hn::LoadU(d16, bb + i)), d16, bd + i);
            }
            for (; i < m; ++i) bd[i] = static_cast<int16_t>(ba[i] + bb[i]);
            for (size_t j = 0; j < m; ++j) td[j] = bd[j];
            continue;
        }
        if (om <= 0x3FFFFFFFULL) {
            // Exact i32 narrowing (|x| <= 2^30 => a+b fits int32_t, 2x SIMD width).
            alignas(64) int32_t ba[kL1TileElems], bb[kL1TileElems], bd[kL1TileElems];
            for (size_t i = 0; i < m; ++i) {
                ba[i] = static_cast<int32_t>(ta[i]);
                bb[i] = static_cast<int32_t>(tb[i]);
            }
            const hn::ScalableTag<int32_t> d32;
            const size_t L32 = hn::Lanes(d32);
            size_t i = 0;
            for (; i + L32 <= m; i += L32) {
                hn::StoreU(hn::Add(hn::LoadU(d32, ba + i), hn::LoadU(d32, bb + i)), d32, bd + i);
            }
            for (; i < m; ++i) bd[i] = ba[i] + bb[i];
            for (size_t j = 0; j < m; ++j) td[j] = bd[j];
            continue;
        }
#endif
        if ((om >> 62) == 0) {
            size_t i = 0;
            for (; i + L64 <= m; i += L64) {
                hn::StoreU(hn::Add(hn::LoadU(d64, ta + i), hn::LoadU(d64, tb + i)), d64, td + i);
            }
            for (; i < m; ++i) td[i] = ta[i] + tb[i];
        } else {
            for (size_t i = 0; i < m; ++i) {
                if (HWY_UNLIKELY(__builtin_add_overflow(ta[i], tb[i], &td[i]))) return false;
            }
        }
    }
    return true;
}

HWY_ATTR bool dot_i64_checked_impl(
    const int64_t* HWY_RESTRICT a, const int64_t* HWY_RESTRICT b, size_t n, int64_t* out_sum) noexcept {
    if (!out_sum) return false;
    int64_t total = 0;

    for (size_t off = 0; off < n; off += kL1TileElems) {
        const size_t m = std::min<size_t>(kL1TileElems, n - off);
        const int64_t* ta = a + off;
        const int64_t* tb = b + off;
        const uint64_t om = sign_mag_or_i64_impl(ta, m) | sign_mag_or_i64_impl(tb, m);

#if HWY_TARGET != HWY_SCALAR
        if (om <= 0x3FFULL) {
            // Exact i16 narrowed MAC (`|x| <= 1024` => `1024 * 1024^2 = 2^30 < INT32_MAX`):
            // `WidenMulPairwiseAdd` runs 4x lanes/cycle (`vpmaddwd` on AVX2/AVX-512, `smull` on NEON).
            alignas(64) int16_t ba[kL1TileElems], bb[kL1TileElems];
            for (size_t i = 0; i < m; ++i) {
                ba[i] = static_cast<int16_t>(ta[i]);
                bb[i] = static_cast<int16_t>(tb[i]);
            }
            const hn::ScalableTag<int32_t> d32;
            const hn::Repartition<int16_t, decltype(d32)> d16;
            const size_t L16 = hn::Lanes(d16);
            auto acc32 = hn::Zero(d32);
            size_t i = 0;
            for (; i + L16 <= m; i += L16) {
                acc32 = hn::Add(acc32, hn::WidenMulPairwiseAdd(d32, hn::LoadU(d16, ba + i), hn::LoadU(d16, bb + i)));
            }
            int64_t tile_sum = hn::ReduceSum(d32, acc32);
            for (; i < m; ++i) tile_sum += int64_t(ba[i]) * int64_t(bb[i]);
            if (HWY_UNLIKELY(__builtin_add_overflow(total, tile_sum, &total))) return false;
            continue;
        }
        if ((om >> 26) == 0) {
            // Exact i32 narrowed MAC (`|x| <= 2^26` => `1024 * 2^52 = 2^62 < INT64_MAX`):
            // Native 32x32->64 `MulEven` (`vpmuldq` on AVX2/AVX-512, `smull` on NEON).
            alignas(64) int32_t ba[kL1TileElems], bb[kL1TileElems];
            for (size_t i = 0; i < m; ++i) {
                ba[i] = static_cast<int32_t>(ta[i]);
                bb[i] = static_cast<int32_t>(tb[i]);
            }
            const hn::ScalableTag<int64_t> d64;
            const hn::ScalableTag<uint64_t> du64;
            const hn::Repartition<int32_t, decltype(d64)> d32;
            const size_t L32 = hn::Lanes(d32);
            auto acc64 = hn::Zero(d64);
            size_t i = 0;
            for (; i + L32 <= m; i += L32) {
                const auto va = hn::LoadU(d32, ba + i);
                const auto vb = hn::LoadU(d32, bb + i);
                const auto va_odd = hn::BitCast(d32, hn::ShiftRight<32>(hn::BitCast(du64, va)));
                const auto vb_odd = hn::BitCast(d32, hn::ShiftRight<32>(hn::BitCast(du64, vb)));
                acc64 = hn::Add(acc64, hn::MulEven(va, vb));
                acc64 = hn::Add(acc64, hn::MulEven(va_odd, vb_odd));
            }
            int64_t tile_sum = hn::ReduceSum(d64, acc64);
            for (; i < m; ++i) tile_sum += int64_t(ba[i]) * int64_t(bb[i]);
            if (HWY_UNLIKELY(__builtin_add_overflow(total, tile_sum, &total))) return false;
            continue;
        }
#endif
        for (size_t i = 0; i < m; ++i) {
            int64_t prod = 0;
            if (HWY_UNLIKELY(__builtin_mul_overflow(ta[i], tb[i], &prod))) return false;
            if (HWY_UNLIKELY(__builtin_add_overflow(total, prod, &total))) return false;
        }
    }
    *out_sum = total;
    return true;
}

HWY_ATTR uint8_t query_lanes_f64() {
    const hn::ScalableTag<double> d;
    return static_cast<uint8_t>(hn::Lanes(d));
}

HWY_ATTR int64_t query_target_id() {
    return HWY_TARGET;
}

HWY_ATTR TileKernelTable make_table() {
    return TileKernelTable{
        hwy::TargetName(HWY_TARGET), &gather_typed_f64_impl,
        &add_f64_impl, &sub_f64_impl, &mul_f64_impl, &div_f64_impl,
        &scale_bias_f64_impl, &fma_f64_impl, &sqrt_f64_impl, &abs_f64_impl,
        &sum_f64_impl, &dot_f64_impl,
        &sign_mag_or_i64_impl, &sum_i64_checked_impl, &add_i64_checked_impl, &dot_i64_checked_impl,
    };
}

} // namespace v16::substrate::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace v16::substrate {

HWY_EXPORT(make_table);
HWY_EXPORT(query_lanes_f64);
HWY_EXPORT(query_target_id);

const HostSimdWitness& host_simd_witness() noexcept {
    static const HostSimdWitness kWitness = []() noexcept {
        HostSimdWitness w;
        w.arch = host_arch();
        static const TileKernelTable kDyn = HWY_DYNAMIC_DISPATCH(make_table)();
        const int64_t tid = HWY_DYNAMIC_DISPATCH(query_target_id)();
        const uint8_t hw_lanes = HWY_DYNAMIC_DISPATCH(query_lanes_f64)();

#if defined(__x86_64__) || defined(_M_X64)
        const bool is_avx3_fast =
#if defined(HWY_AVX3_DL)
            (tid == HWY_AVX3_DL) ||
#endif
#if defined(HWY_AVX3_ZEN4)
            (tid == HWY_AVX3_ZEN4) ||
#endif
#if defined(HWY_AVX3_SPR)
            (tid == HWY_AVX3_SPR) ||
#endif
            false;

        if (is_avx3_fast) {
            w.tier = SimdTier::Avx512;
            w.lanes_f64 = 8;
            w.unroll_factor = 1;
            w.needs_vzeroupper = true;
            w.wide_threshold = 0;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kDyn;
            w.large_reduction_kernels = &kDyn;
            return w;
        }
        if (tid == HWY_AVX3) {
#if (HWY_TARGETS & HWY_AVX2) != 0
            // Skylake-X / Cascade Lake policy: avoid 512-bit ZMM downclock below 4096 elements.
            static const TileKernelTable kAvx2 = N_AVX2::make_table();
            w.tier = SimdTier::Avx2;
            w.lanes_f64 = 4;
            w.unroll_factor = 2;
            w.needs_vzeroupper = true;
            w.wide_threshold = 4096;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kAvx2;
            w.large_reduction_kernels = &kDyn;
            return w;
#else
            w.tier = SimdTier::Avx512;
            w.lanes_f64 = 8;
            w.unroll_factor = 1;
            w.needs_vzeroupper = true;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kDyn;
            w.large_reduction_kernels = &kDyn;
            return w;
#endif
        }
        if (tid == HWY_AVX2) {
            w.tier = SimdTier::Avx2;
            w.lanes_f64 = 4;
            w.unroll_factor = 2;
            w.needs_vzeroupper = true;
            w.wide_threshold = 0;
            w.primary_stencils = stencils::kTable_x86_64;
            w.large_buf_stencils = stencils::kTable_x86_64;
            w.primary_reduction_kernels = &kDyn;
            w.large_reduction_kernels = &kDyn;
            return w;
        }
        if (tid == HWY_SSE4 || hw_lanes >= 2) {
            w.tier = SimdTier::Sse4;
            w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 2;
            w.unroll_factor = 1;
            w.needs_vzeroupper = false;
            w.primary_reduction_kernels = &kDyn;
            w.large_reduction_kernels = &kDyn;
            return w;
        }
        w.tier = SimdTier::Scalar;
        w.lanes_f64 = 1;
        w.unroll_factor = 1;
        w.primary_reduction_kernels = &kDyn;
        w.large_reduction_kernels = &kDyn;
        return w;
#else
        const bool is_sve =
#if defined(HWY_SVE)
            (tid == HWY_SVE) ||
#endif
#if defined(HWY_SVE2)
            (tid == HWY_SVE2) ||
#endif
#if defined(HWY_SVE_256)
            (tid == HWY_SVE_256) ||
#endif
#if defined(HWY_SVE2_128)
            (tid == HWY_SVE2_128) ||
#endif
            false;
        if (is_sve) {
            w.tier = SimdTier::Sve;
            w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 2;
            w.unroll_factor = (w.lanes_f64 == 2) ? 4 : ((w.lanes_f64 == 4) ? 2 : 1);
        }
#if defined(HWY_RVV)
        else if (tid == HWY_RVV) {
            w.tier = SimdTier::Rvv;
            w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 2;
            w.unroll_factor = (w.lanes_f64 == 2) ? 2 : 1;
        }
#endif
        else {
            w.tier = (hw_lanes >= 2) ? SimdTier::Neon : SimdTier::Scalar;
            w.lanes_f64 = (hw_lanes >= 2) ? hw_lanes : 1;
#if defined(__APPLE__)
            w.unroll_factor = (w.lanes_f64 == 2) ? 4 : 1;
#else
            w.unroll_factor = (w.lanes_f64 == 2) ? 2 : 1;
#endif
        }
        w.needs_vzeroupper = false;
        w.wide_threshold = 0;
        w.primary_stencils = (w.arch == TargetArch::ARM64 && w.tier != SimdTier::Scalar) ? stencils::kTable_arm64 : nullptr;
        w.large_buf_stencils = w.primary_stencils;
        w.primary_reduction_kernels = &kDyn;
        w.large_reduction_kernels = &kDyn;
        return w;
#endif
    }();
    return kWitness;
}

const HostSimdWitness& witness_for_arch(TargetArch arch) noexcept {
    const auto& hw = host_simd_witness();
    if (arch == hw.arch) return hw;
    if (arch == TargetArch::X86_64) {
        static const HostSimdWitness kCrossX64 = HostSimdWitness::for_testing(
            SimdTier::Avx2, TargetArch::X86_64, 4, 2, true, 0,
            stencils::kTable_x86_64, stencils::kTable_x86_64, hw.primary_reduction_kernels);
        return kCrossX64;
    }
    static const HostSimdWitness kCrossArm = HostSimdWitness::for_testing(
        SimdTier::Neon, TargetArch::ARM64, 2, 4, false, 0,
        stencils::kTable_arm64, stencils::kTable_arm64, hw.primary_reduction_kernels);
    return kCrossArm;
}

const TileKernelTable& tile_kernels() noexcept {
    return host_simd_witness().select_reduction_kernels();
}

} // namespace v16::substrate
#endif
