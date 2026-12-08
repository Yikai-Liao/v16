#pragma once

// ============================================================================
// HostSimdWitness: Immutable Capability Token (`fearless_simd` + Highway)
// ----------------------------------------------------------------------------
// Hides CPUID / HWCAP / Highway `Lanes()` probing, Skylake-X/Cascade Lake
// AVX-512 downclock avoidance (`wide_threshold`), Apple M-series 4-pipe NEON
// unroll sizing, and Highway kernel bank dispatch.
//
// Contract:
//   - Minted once at startup via `host_simd_witness()`. Default construction
//     is private so callers cannot forge hardware capabilities.
//   - `step_f64() = lanes_f64 * unroll_factor` reports the per-iteration `f64`
//     throughput width for host diagnostics and loop tiling.
//   - `select_reduction_kernels(n)` transparently routes `< wide_threshold`
//     buffers to frequency-safe primary kernels and `>= wide_threshold`
//     buffers to maximum-width throughput kernels.
// ============================================================================

#include "substrate/arch_traits.hpp"
#include "substrate/tile_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace v16::substrate {

enum class SimdTier : uint8_t {
    Scalar = 0,
    Sse4,
    Avx2,
    Avx512,
    Neon,
    Sve,
    Rvv,
};

constexpr std::string_view simd_tier_name(SimdTier t) noexcept {
    switch (t) {
        case SimdTier::Scalar: return "scalar";
        case SimdTier::Sse4:   return "sse4";
        case SimdTier::Avx2:   return "avx2";
        case SimdTier::Avx512: return "avx512";
        case SimdTier::Neon:   return "neon";
        case SimdTier::Sve:    return "sve";
        case SimdTier::Rvv:    return "rvv";
    }
    return "scalar";
}

class HostSimdWitness {
    HostSimdWitness() = default;

public:
    SimdTier tier = SimdTier::Scalar;
    TargetArch arch = TargetArch::ARM64;
    uint8_t lanes_f64 = 1;
    uint8_t unroll_factor = 1;
    uint32_t wide_threshold = 0;

    const TileKernelTable* primary_reduction_kernels = nullptr;
    const TileKernelTable* large_reduction_kernels = nullptr;

    constexpr size_t step_f64() const noexcept {
        return static_cast<size_t>(lanes_f64) * static_cast<size_t>(unroll_factor);
    }

    constexpr const TileKernelTable& select_reduction_kernels(size_t est_elems = 0) const noexcept {
        if (wide_threshold > 0 && est_elems >= wide_threshold && large_reduction_kernels != nullptr)
            return *large_reduction_kernels;
        return *primary_reduction_kernels;
    }

    friend const HostSimdWitness& host_simd_witness() noexcept;
};

const HostSimdWitness& host_simd_witness() noexcept;

} // namespace v16::substrate
