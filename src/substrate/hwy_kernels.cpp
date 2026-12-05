#include "substrate/hwy_kernels.hpp"
#include "substrate/bedrock_hooks.hpp"

#include <cmath>
#include <cstring>
#include <memory>

#include <hwy/highway.h>
#include <hwy/contrib/sort/vqsort.h>

namespace fulmen::substrate::hwy_kernels {
namespace hn = hwy::HWY_NAMESPACE;

int64_t sum_i64(const int64_t* HWY_RESTRICT data, size_t n) noexcept {
    const hn::ScalableTag<int64_t> d;
    const size_t L = hn::Lanes(d), s4 = L * 4;
    auto v0 = hn::Zero(d), v1 = hn::Zero(d), v2 = hn::Zero(d), v3 = hn::Zero(d);
    size_t i = 0;
    for (; i + s4 <= n; i += s4) {
        v0 = hn::Add(v0, hn::LoadU(d, data + i));
        v1 = hn::Add(v1, hn::LoadU(d, data + i + L));
        v2 = hn::Add(v2, hn::LoadU(d, data + i + L * 2));
        v3 = hn::Add(v3, hn::LoadU(d, data + i + L * 3));
    }
    v0 = hn::Add(hn::Add(v0, v1), hn::Add(v2, v3));
    for (; i + L <= n; i += L) v0 = hn::Add(v0, hn::LoadU(d, data + i));
    uint64_t total = uint64_t(hn::ReduceSum(d, v0));
    for (; i < n; ++i) total += uint64_t(data[i]);
    return int64_t(total);
}

double sum_f64(const double* HWY_RESTRICT data, size_t n) noexcept {
    const hn::ScalableTag<double> d;
    const size_t L = hn::Lanes(d), s4 = L * 4;
    auto v0 = hn::Zero(d), v1 = hn::Zero(d), v2 = hn::Zero(d), v3 = hn::Zero(d);
    size_t i = 0;
    for (; i + s4 <= n; i += s4) {
        v0 = hn::Add(v0, hn::LoadU(d, data + i));
        v1 = hn::Add(v1, hn::LoadU(d, data + i + L));
        v2 = hn::Add(v2, hn::LoadU(d, data + i + L * 2));
        v3 = hn::Add(v3, hn::LoadU(d, data + i + L * 3));
    }
    v0 = hn::Add(hn::Add(v0, v1), hn::Add(v2, v3));
    for (; i + L <= n; i += L) v0 = hn::Add(v0, hn::LoadU(d, data + i));
    double total = hn::ReduceSum(d, v0);
    for (; i < n; ++i) total += data[i];
    return total;
}

double dot_f64(const double* HWY_RESTRICT a, const double* HWY_RESTRICT b, size_t n) noexcept {
    const hn::ScalableTag<double> d;
    const size_t L = hn::Lanes(d), s4 = L * 4;
    auto a0 = hn::Zero(d), a1 = hn::Zero(d), a2 = hn::Zero(d), a3 = hn::Zero(d);
    size_t i = 0;
    for (; i + s4 <= n; i += s4) {
        a0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), a0);
        a1 = hn::MulAdd(hn::LoadU(d, a + i + L), hn::LoadU(d, b + i + L), a1);
        a2 = hn::MulAdd(hn::LoadU(d, a + i + L * 2), hn::LoadU(d, b + i + L * 2), a2);
        a3 = hn::MulAdd(hn::LoadU(d, a + i + L * 3), hn::LoadU(d, b + i + L * 3), a3);
    }
    a0 = hn::Add(hn::Add(a0, a1), hn::Add(a2, a3));
    for (; i + L <= n; i += L) a0 = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), a0);
    double total = hn::ReduceSum(d, a0);
    for (; i < n; ++i) total = std::fma(a[i], b[i], total);
    return total;
}

size_t count_byte_u8(const uint8_t* HWY_RESTRICT data, size_t n, uint8_t needle) noexcept {
    size_t count = 0, i = 0;
    if (n < 64) {
        const uint64_t bcast = 0x0101010101010101ULL * needle;
        for (; i + 8 <= n; i += 8) {
            uint64_t w = 0; std::memcpy(&w, data + i, 8);
            uint64_t x = w ^ bcast;
            count += size_t(__builtin_popcountll((x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL));
        }
        for (; i < n; ++i) count += (data[i] == needle);
        return count;
    }
    const hn::ScalableTag<uint8_t> d;
    const size_t L = hn::Lanes(d);
    const auto vn = hn::Set(d, needle);
    while (i + L <= n) {
        auto vacc = hn::Zero(d);
        size_t chunks = (n - i) / L;
        if (chunks > 250) chunks = 250;
        for (size_t k = 0; k < chunks; ++k, i += L) vacc = hn::Sub(vacc, hn::VecFromMask(d, hn::Eq(hn::LoadU(d, data + i), vn)));
        alignas(64) uint8_t tmp[128];
        hn::StoreU(vacc, d, tmp);
        for (size_t l = 0; l < L; ++l) count += tmp[l];
    }
    for (; i < n; ++i) count += (data[i] == needle);
    return count;
}

namespace {

inline uint64_t f64_key(double v) noexcept {
    if (v == 0.0) v = +0.0;
    uint64_t b = 0; std::memcpy(&b, &v, 8);
    return (b >> 63) ? ~b : (b ^ (1ULL << 63));
}

struct SortScratch {
    std::unique_ptr<hwy::uint128_t[]> buf;
    size_t cap = 0;
    hwy::uint128_t* ensure(size_t n) { if (n > cap) { buf = std::make_unique_for_overwrite<hwy::uint128_t[]>(n); cap = n; } return buf.get(); }
    void trim(size_t n) { if (n > (1u << 20)) { buf.reset(); cap = 0; } }
};
thread_local SortScratch g_sort_scratch;

} // namespace

bool stable_argsort_f64(const double* HWY_RESTRICT keys, uint32_t* HWY_RESTRICT out_idx, size_t n, int desc) noexcept {
    if (auto fn = bedrock_registry().order.argsort_f64) {
        for (size_t i = 0; i < n; ++i) if (std::isnan(keys[i])) return false;
        fn(keys, out_idx, n, desc);
        return true;
    }
    if (n == 0) return true;
    if (n == 1) { if (std::isnan(keys[0])) return false; out_idx[0] = 0; return true; }
    hwy::uint128_t* p = g_sort_scratch.ensure(n);
    const uint64_t mask = desc ? ~0ULL : 0ULL;
    for (size_t i = 0; i < n; ++i) {
        if (HWY_UNLIKELY(std::isnan(keys[i]))) return false;
        p[i].hi = f64_key(keys[i]) ^ mask;
        p[i].lo = uint64_t(i);
    }
    hwy::VQSort(p, n, hwy::SortAscending{});
    for (size_t i = 0; i < n; ++i) out_idx[i] = uint32_t(p[i].lo);
    g_sort_scratch.trim(n);
    return true;
}

void stable_argsort_i64(const int64_t* HWY_RESTRICT keys, uint32_t* HWY_RESTRICT out_idx, size_t n, int desc) noexcept {
    if (auto fn = bedrock_registry().order.argsort_i64) { fn(keys, out_idx, n, desc); return; }
    if (n == 0) return;
    if (n == 1) { out_idx[0] = 0; return; }
    hwy::uint128_t* p = g_sort_scratch.ensure(n);
    const uint64_t mask = desc ? ~0ULL : 0ULL;
    for (size_t i = 0; i < n; ++i) { p[i].hi = (uint64_t(keys[i]) ^ (1ULL << 63)) ^ mask; p[i].lo = uint64_t(i); }
    hwy::VQSort(p, n, hwy::SortAscending{});
    for (size_t i = 0; i < n; ++i) out_idx[i] = uint32_t(p[i].lo);
    g_sort_scratch.trim(n);
}

const char* active_simd_target_name() noexcept { return hwy::TargetName(HWY_TARGET); }

} // namespace fulmen::substrate::hwy_kernels
