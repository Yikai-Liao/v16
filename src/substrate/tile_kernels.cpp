#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS ((1LL << 4) | (1LL << 6) | (1LL << 7) | (1LL << 12))
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/substrate/tile_kernels.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "substrate/tile_kernels.hpp"
#include <cmath>
#include <cstring>

HWY_BEFORE_NAMESPACE();
namespace fulmen::substrate::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

HWY_ATTR bool gather_pyfloat_f64_impl(void* const* HWY_RESTRICT items, uintptr_t pyfloat_tp, double* HWY_RESTRICT dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const auto* p0 = static_cast<const char*>(items[i]);
        const auto* p1 = static_cast<const char*>(items[i + 1]);
        const auto* p2 = static_cast<const char*>(items[i + 2]);
        const auto* p3 = static_cast<const char*>(items[i + 3]);
        uintptr_t t0, t1, t2, t3;
        std::memcpy(&t0, p0 + 8, 8); std::memcpy(&t1, p1 + 8, 8);
        std::memcpy(&t2, p2 + 8, 8); std::memcpy(&t3, p3 + 8, 8);
        if (HWY_UNLIKELY(((t0 ^ pyfloat_tp) | (t1 ^ pyfloat_tp) | (t2 ^ pyfloat_tp) | (t3 ^ pyfloat_tp)) != 0))
            return false;
        std::memcpy(dst + i, p0 + 16, 8); std::memcpy(dst + i + 1, p1 + 16, 8);
        std::memcpy(dst + i + 2, p2 + 16, 8); std::memcpy(dst + i + 3, p3 + 16, 8);
    }
    for (; i < n; ++i) {
        const auto* p = static_cast<const char*>(items[i]);
        uintptr_t t; std::memcpy(&t, p + 8, 8);
        if (HWY_UNLIKELY(t != pyfloat_tp)) return false;
        std::memcpy(dst + i, p + 16, 8);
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
HWY_ATTR int64_t sum_i64_impl(const int64_t* HWY_RESTRICT a, size_t n) noexcept {
    const hn::ScalableTag<int64_t> d; const size_t L = hn::Lanes(d);
    auto v0 = hn::Zero(d); size_t i = 0;
    for (; i + L <= n; i += L) v0 = hn::Add(v0, hn::LoadU(d, a + i));
    uint64_t s = uint64_t(hn::ReduceSum(d, v0));
    for (; i < n; ++i) s += uint64_t(a[i]);
    return int64_t(s);
}

inline TileKernelTable make_table() noexcept {
    return TileKernelTable{
        hwy::TargetName(HWY_TARGET), &gather_pyfloat_f64_impl,
        &add_f64_impl, &sub_f64_impl, &mul_f64_impl, &div_f64_impl,
        &scale_bias_f64_impl, &fma_f64_impl, &sqrt_f64_impl, &abs_f64_impl,
        &sum_f64_impl, &dot_f64_impl, &sum_i64_impl,
    };
}

} // namespace fulmen::substrate::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace fulmen::substrate {
namespace {
TileKernelTable select_best_table() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#if (HWY_TARGETS & HWY_AVX3) != 0
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq"))
        return N_AVX3::make_table();
#endif
#if (HWY_TARGETS & HWY_AVX2) != 0
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return N_AVX2::make_table();
#endif
#if (HWY_TARGETS & HWY_SSE4) != 0
    if (__builtin_cpu_supports("sse4.2"))
        return N_SSE4::make_table();
#endif
#endif
    return HWY_STATIC_DISPATCH(make_table)();
}
} // namespace

const TileKernelTable& tile_kernels() noexcept {
    static const TileKernelTable kTable = select_best_table();
    return kTable;
}
} // namespace fulmen::substrate
#endif
