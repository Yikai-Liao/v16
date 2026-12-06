// SPDX-License-Identifier: MIT
#pragma once

/**
 * Pure POD 64-byte external memory span view shared across `_v16` and `v16_substrate`.
 *
 * Hides:
 *   - Unified numeric, bit-packed Arrow boolean, and Arrow UTF-8 offset/payload descriptors;
 *   - Separate child and StructArray parent validity bitmaps with sub-byte bit offsets;
 *   - Zero `<Python.h>` / OS / Highway dependencies so `v16_substrate` and `unipar` workers
 *     can consume pinned zero-copy buffers directly.
 *
 * Caller contract:
 *   The owning thread pins underlying Python/Arrow buffers for the entire lifetime during
 *   which this view is read or written. Check `ok()` before accessing `data`.
 *
 * Failure semantics:
 *   Invalid views carry `dtype == SpanDType::Invalid` (`ok() == false`) and null pointers.
 */

#include <cstdint>
#include <type_traits>

namespace v16::substrate {

enum class SpanDType : uint8_t {
    Invalid = 0,
    F64,
    F32,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    BoolByte,     // PEP 3118 '?' / 1-byte boolean (0 or 1)
    BoolBitArrow, // Arrow "b" LSB-first 1-bit packed boolean (uses `bit_offset`)
    Utf8Arrow32,  // Arrow "u": `data` = int32_t offsets[len+1], `aux_data` = unshifted chars
    Utf8Arrow64,  // Arrow "U": `data` = int64_t offsets[len+1], `aux_data` = unshifted chars
};

inline constexpr uint32_t SPAN_REQ_READONLY = 0u;
inline constexpr uint32_t SPAN_REQ_WRITABLE = 1u << 0;
inline constexpr uint32_t SPAN_REQ_CONTIGUOUS_1D = 1u << 1;
inline constexpr uint32_t SPAN_REQ_REJECT_NULLS = 1u << 2;

inline constexpr uint8_t SPAN_FLAG_NONE = 0u;
inline constexpr uint8_t SPAN_FLAG_WRITABLE = 1u << 0;
inline constexpr uint8_t SPAN_FLAG_ARROW = 1u << 1;
inline constexpr uint8_t SPAN_FLAG_STRUCT_CHILD = 1u << 2;
inline constexpr uint8_t SPAN_FLAG_CONTIGUOUS = 1u << 3;

/**
 * Return the element byte width of a span dtype (0 for bit-packed or invalid dtypes).
 *
 * Parameters
 * ----------
 * dt : SpanDType
 *     Span element type tag.
 *
 * Returns
 * -------
 * int64_t
 *     Byte width per element (or per offset entry for Arrow UTF-8), or 0 if bit-packed/invalid.
 */
[[nodiscard]] constexpr int64_t span_dtype_elem_bytes(SpanDType dt) noexcept {
    switch (dt) {
        case SpanDType::F64:
        case SpanDType::I64:
        case SpanDType::U64:
        case SpanDType::Utf8Arrow64: return 8;
        case SpanDType::F32:
        case SpanDType::I32:
        case SpanDType::U32:
        case SpanDType::Utf8Arrow32: return 4;
        case SpanDType::I16:
        case SpanDType::U16: return 2;
        case SpanDType::I8:
        case SpanDType::U8:
        case SpanDType::BoolByte: return 1;
        case SpanDType::BoolBitArrow:
        case SpanDType::Invalid: return 0;
    }
    return 0;
}

struct alignas(64) ExternalSpanView {
    void* data = nullptr;                          // +0:  nullptr when len == 0; else offset-adjusted
    const void* aux_data = nullptr;                // +8:  Arrow UTF-8 char buffer[2] (UNSHIFTED; nullptr if empty)
    const uint8_t* validity_bits = nullptr;        // +16: child/array buffer[0] + (total_offset >> 3)
    const uint8_t* parent_validity_bits = nullptr; // +24: StructArray parent buffer[0] + (parent_offset >> 3)
    int64_t len = 0;                               // +32: logical element count (>= 0)
    int64_t byte_stride = 0;                       // +40: axis-0 byte stride (== elem_bytes when contiguous)
    int64_t total_elem_offset = 0;                 // +48: total_offset (parent_offset + child_offset)
    SpanDType dtype = SpanDType::Invalid;          // +56
    uint8_t bit_offset = 0;                        // +57: [0..7] residual bit offset for validity_bits / BoolBitArrow
    uint8_t parent_bit_offset = 0;                 // +58: [0..7] residual bit offset for parent_validity_bits
    uint8_t flags = SPAN_FLAG_NONE;                // +59: SPAN_FLAG_* bitmask
    uint8_t reserved_[4]{};                        // +60..+63

    [[nodiscard]] bool ok() const noexcept { return dtype != SpanDType::Invalid; }
    [[nodiscard]] bool has_nulls() const noexcept {
        return validity_bits != nullptr || parent_validity_bits != nullptr;
    }
    [[nodiscard]] bool is_writable() const noexcept { return (flags & SPAN_FLAG_WRITABLE) != 0; }
};

static_assert(sizeof(ExternalSpanView) == 64, "ExternalSpanView must be exactly 64 bytes");
static_assert(std::is_trivially_copyable_v<ExternalSpanView>, "ExternalSpanView must be trivially copyable");

} // namespace v16::substrate
