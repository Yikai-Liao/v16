// SPDX-License-Identifier: MIT
#pragma once

/**
 * Public `Py_BUILD_CORE`-free interface to CPython 3.15+ internal bytecode, PEP 659
 * inline-cache, `ht_cached_keys`, and `PyDictValues` helpers.
 *
 * Hides:
 *   - All `<internal/pycore_*.h>` includes inside the sole `cpython_core_island.cpp` TU;
 *   - `_PyCode_CODE`, `_PyOpcode_Deopt`, `_PyOpcode_Caches`, and `PyCodeAddressRange`;
 *   - `_PyAttrCache`, `_PyLoadMethodCache`, `PyHeapTypeObject::ht_cached_keys`, and
 *     `PyDictValues` insertion-order maintenance;
 *   - Compile-time `abi_layout.hpp` `Py_BUILD_CORE` `static_assert` verification.
 *
 * Caller contract:
 *   Callers must NEVER define `Py_BUILD_CORE`. Pass valid `PyCodeObject*`, `PyTypeObject*`,
 *   or `PyObject*` pointers on an attached Python thread.
 *
 * Failure semantics:
 *   All query functions are `noexcept` and return empty/false results without leaving stale
 *   Python errors on failure.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <cstddef>
#include <cstdint>

#include "substrate/external_span_view.hpp"

namespace v16::core {

struct CoreCodeUnit {
    uint8_t code = 0;
    uint8_t arg = 0;
};
static_assert(sizeof(CoreCodeUnit) == 2u, "CoreCodeUnit must match 2-byte _Py_CODEUNIT");

struct CoreLineCursor {
    alignas(8) std::byte opaque[128]{};
    int32_t ar_start = 0;
    int32_t ar_end = 0;
    int32_t ar_line = 0;
    uint8_t valid = 0;
};

struct CoreIcAttrHint {
    bool valid = false;
    bool is_slot = false;
    uint32_t tp_ver = 0;
    int32_t byte_offset = 0;
};

struct CoreIcMethHint {
    bool valid = false;
    uint32_t tp_ver = 0;
    PyFunctionObject* fn = nullptr;
};

struct CorePicAttrLayout {
    bool found = false;
    bool is_slot = false;
    bool can_store = false;
    uint16_t slot_idx = 0;
    int32_t offset = 0;
};

struct CoreInlineShadowGuard {
    bool ok = false;
    const void* dk_ptr = nullptr;
    int32_t match_idx = -1;
    int32_t dk_nentries_off = 0;
    int32_t dk_version_off = 0;
    uint32_t dk_version = 0;
    int64_t nentries = 0;
};

/** Return raw wordcode array and element count for `co`. */
[[nodiscard]] const CoreCodeUnit* code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept;

/** Return 256-entry `_PyOpcode_Deopt` table. */
[[nodiscard]] const uint8_t* opcode_deopt_table() noexcept;

/** Return 256-entry `_PyOpcode_Caches` table. */
[[nodiscard]] const uint8_t* opcode_caches_table() noexcept;

/** Initialize a monotonic O(N) CPython line-table cursor for `co`. */
void line_cursor_init(PyCodeObject* co, CoreLineCursor& cur) noexcept;

/** Advance `cur` monotonically to `byte_off` and return the source line number. */
[[nodiscard]] uint32_t line_cursor_advance(
    CoreLineCursor& cur, int32_t byte_off, int32_t fallback_line) noexcept;

/** Read a speculative PEP 659 attribute inline cache entry. */
[[nodiscard]] CoreIcAttrHint read_ic_attr(uint8_t raw_op, const CoreCodeUnit* cache_ptr) noexcept;

/** Read a speculative PEP 659 method inline cache entry. */
[[nodiscard]] CoreIcMethHint read_ic_method(uint8_t raw_op, const CoreCodeUnit* cache_ptr) noexcept;

/** Resolve fixed-slot or inline-values attribute layout for `(tp, name)` (3.15t-safe). */
[[nodiscard]] CorePicAttrLayout resolve_pic_attr_layout(PyTypeObject* tp, PyObject* name) noexcept;

/** Extract ordered unicode key names from `tp->ht_cached_keys` (`0` if unsupported). */
[[nodiscard]] int extract_inline_keys(
    PyTypeObject* tp, PyObject** out_names, int max_names) noexcept;

/** Initialize `k` inline-values fields on a freshly allocated heap instance after validating key order. */
[[nodiscard]] bool init_inline_values(
    PyObject* obj, PyTypeObject* tp, PyObject* const* names, PyObject* const* fields, int64_t k) noexcept;

/** Inspect GIL inline-values layout to build an inline method-shadowing guard. */
[[nodiscard]] CoreInlineShadowGuard inspect_inline_shadow_guard(
    PyTypeObject* tp, PyObject* name) noexcept;

/** Return true iff `self` has generic attribute lookup and no instance attribute shadowing `name`. */
[[nodiscard]] bool instance_has_no_shadowing_attr(
    PyObject* self, PyTypeObject* tp, PyObject* name) noexcept;

/** Store a Python object into an inline-values slot, maintaining insertion order. */
[[nodiscard]] bool store_inline_value_obj(
    PyObject* obj, PyTypeObject* tp, int32_t byte_off, uint16_t slot_idx, PyObject* val) noexcept;

/** Store a float64 into an inline-values slot (reusing refcnt==1 PyFloat when possible). */
[[nodiscard]] int64_t store_inline_value_f64(
    PyObject* obj, PyTypeObject* tp, int32_t byte_off, uint16_t slot_idx, double val) noexcept;

/** Thread-safe MRO attribute lookup returning a new strong reference (or `nullptr`). */
[[nodiscard]] PyObject* lookup_type_attr_ref(PyTypeObject* tp, PyObject* name) noexcept;

/** Acquire-load `self`'s managed dict pointer (`nullptr` if unmaterialized). */
[[nodiscard]] PyDictObject* get_managed_dict(PyObject* self) noexcept;

/** Release-store a newly owned `PyDictObject*` into `self`'s managed dict slot (no unexported APIs). */
void publish_managed_dict(PyObject* self, PyDictObject* dict) noexcept;

/** Atomically take and null out `self`'s managed dict pointer during dealloc/clear. */
[[nodiscard]] PyDictObject* take_managed_dict(PyObject* self) noexcept;

/** Return true iff `self` has a non-null managed weakref list head. */
[[nodiscard]] bool has_managed_weakrefs(PyObject* self) noexcept;

/** Dynamic 3.15t SWAR alloc guard: verify `INLINE_VALUES` flag and `_PyInlineValuesSize >= 16 + 8*N`. */
[[nodiscard]] bool can_init_swar_inline_315t(PyTypeObject* tp, uint8_t num_slots) noexcept;

/** Verify `tp` retains CPython's default `__dict__`/`__getstate__`/`__reduce*` descriptors. */
[[nodiscard]] bool has_default_swar_descriptors(PyTypeObject* tp) noexcept;

struct CoreArrayDescr {
    const void* ob_descr = nullptr;
    v16::substrate::SpanDType dtype = v16::substrate::SpanDType::Invalid;
    char typecode = '\0';
};

inline constexpr size_t NUM_ARRAY_NUMERIC_DESCRS = 12u;

/** Return process-lifetime cached `array.array` type (`nullptr` on import failure). */
[[nodiscard]] PyTypeObject* array_type() noexcept;

/** Return 12 cached numeric `(ob_descr, SpanDType, typecode)` entries (`nullptr` on failure). */
[[nodiscard]] const CoreArrayDescr* array_numeric_descrs() noexcept;

/** Map a raw `arrayobject::ob_descr` pointer to its `CoreArrayDescr` (`Invalid` if unknown). */
[[nodiscard]] CoreArrayDescr classify_array_descr(const void* ob_descr) noexcept;

/** Classify an exact `array.array` instance via its `ob_descr` (`Invalid` if non-numeric). */
[[nodiscard]] CoreArrayDescr classify_array_obj(PyObject* obj) noexcept;

/** Look up cached `CoreArrayDescr` for a numeric `array.array` typecode (`Invalid` if none). */
[[nodiscard]] CoreArrayDescr array_descr_for_typecode(char typecode) noexcept;

} // namespace v16::core
