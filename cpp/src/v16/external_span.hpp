// SPDX-License-Identifier: MIT
#pragma once

/**
 * Unified zero-copy ExternalSpan adapter and LIFO `TlsSpanNursery` unwind frame.
 *
 * Hides:
 *   - PEP 3118 Buffer Protocol validation (`ndim == 1`, writable stride > 0, `format == nullptr`
 *     -> `'B'`, native endianness, itemsize check, `Py_buffer` pin);
 *   - Apache Arrow C Data (`__arrow_c_array__`) & C Stream (`__arrow_c_stream__`) PyCapsule
 *     adapters implementing all 6 Arrow ABI invariants with zero `libarrow` dependency;
 *   - Custom `__v16_span_protocol__` capsule vtable support;
 *   - Exception-preserving LIFO `TlsSpanNursery` (`PyErr_GetRaisedException`/`SetRaisedException`).
 *
 * Caller contract:
 *   Acquire spans on an attached Python thread inside a `SpanScopeGuard` (or matched
 *   `v16_acquire_external_span` / `v16_release_external_span` watermark pair). Returned
 *   `ExternalSpanView` values remain valid until `span_nursery_leave(mark)`.
 *
 * Failure semantics:
 *   Unsupported dtypes, non-native endianness, consumed capsules (`release == nullptr`),
 *   writable requests on read-only/non-positive-stride views, or malformed Arrow structs return
 *   `nullptr` / `0` with Python error state cleared for clean fallback.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <cstddef>
#include <cstdint>

#include "substrate/external_span_view.hpp"

namespace v16 {

inline constexpr uint32_t SPAN_PROTOCOL_ABI_V1 = 1u;

struct V16SpanProtocolV1 {
    uint32_t abi_version;
    int (*acquire_span)(
        PyObject* obj, uint32_t req_flags, v16::substrate::ExternalSpanView* out_view,
        void** out_token) noexcept;
    void (*release_span)(PyObject* obj, void* token) noexcept;
};

[[nodiscard]] uint64_t span_nursery_enter() noexcept;
[[nodiscard]] uint64_t span_nursery_depth() noexcept;
void span_nursery_leave(uint64_t mark) noexcept;

[[nodiscard]] const v16::substrate::ExternalSpanView* acquire_external_span(
    PyObject* obj, uint32_t req_flags, int32_t struct_field_idx = -1) noexcept;

struct ArrowStreamHandle;

[[nodiscard]] ArrowStreamHandle* acquire_arrow_stream(
    PyObject* obj, uint32_t req_flags) noexcept;

/**
 * Pull the next batch from an acquired `ArrowStreamHandle`.
 *
 * Returns `1` on a valid batch (`*out_view` populated), `0` on end-of-stream, or `-1` on error.
 */
[[nodiscard]] int64_t advance_arrow_stream_batch(
    ArrowStreamHandle* stream, v16::substrate::ExternalSpanView* out_view,
    int32_t struct_field_idx = -1) noexcept;

struct SpanScopeGuard {
    uint64_t mark = 0;

    SpanScopeGuard() noexcept : mark(span_nursery_enter()) {}
    ~SpanScopeGuard() noexcept { span_nursery_leave(mark); }
    SpanScopeGuard(const SpanScopeGuard&) = delete;
    SpanScopeGuard& operator=(const SpanScopeGuard&) = delete;
};

} // namespace v16

extern "C" {

uint64_t v16_span_nursery_enter() noexcept;
int64_t v16_acquire_external_span(
    PyObject* obj, uint32_t req_flags, int32_t struct_field_idx,
    v16::substrate::ExternalSpanView* out_view) noexcept;
void v16_release_external_span(uint64_t mark) noexcept;

} // extern "C"
