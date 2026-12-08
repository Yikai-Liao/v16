// SPDX-License-Identifier: MIT
#pragma once

/**
 * Single-Layout 48 B `SWAR_UNIFIED_RC` Object Model for CPython 3.15 / 3.15t.
 *
 * Hides:
 *   - Unified 48 B PreHeader + PyObject prefix + 8 B `SwarHeader` + 8 B 2-bit `slot_tags` +
 *     `N * 8 B` raw slots (`1 <= N <= 30`, `Empty=0, Int64=1, Float64=2, PyObj=3`);
 *   - GIL dual-gate (`fast_gate == shape_id && managed_dict == nullptr`) and 3.15t zero-STW
 *     `PyObject::ob_mutex` CAS(0->1)/CAS(1->0) synchronization with `PyMutex_Unlock` fallback;
 *   - CPython lifecycle hooks (`tp_alloc`, `tp_free`, `tp_dealloc` with iterative worklist,
 *     `tp_traverse`, `tp_clear`, `tp_getattro`, `tp_setattro`) plus injected `tp_dict`
 *     `"__dict__"` (`PyGetSetDescrObject`) and `"__getstate__"` C method descriptors;
 *   - Pure-scalar-only untracked birth (immediate `PyObject_GC_Track` on any `PyObject_IS_GC`
 *     store or materialization) and 3-phase lock-separated materialization.
 *
 * Caller contract:
 *   Call from an attached Python thread. Register eligible heap types with `register_type(...)`.
 *   Never call `_PyEval_StopTheWorld` or define `Py_BUILD_CORE` here.
 *
 * Failure semantics:
 *   Ineligible types (`N == 0`, `N > 30`, custom `__getattribute__`/`__setattr__`/`__getstate__`/
 *   `__reduce*`, non-default `tp_alloc`/`tp_free`, etc.) cleanly return `false` from
 *   `register_type` and remain unmodified stock CPython types.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <atomic>
#include <cstdint>
#include <memory>

#include "v16/abi_layout.hpp"

namespace v16::swar {

struct SwarLiveTracker;

struct SwarShapeDescriptor {
    PyTypeObject* exact_type = nullptr; // Non-owning; cleaned via type_weakref on type dealloc
    uint32_t shape_id = 0;              // 1..65535
    uint8_t num_slots = 0;              // 1..30 (SWAR_MAX_SLOTS)
    std::atomic<bool> mutable pure_scalar_only{false};
    std::atomic<bool> mutable demoted{false};
    std::atomic<uint32_t> mutable unshadowed_tp_ver{0};

    allocfunc orig_alloc = nullptr;
    freefunc orig_free = nullptr;
    getattrofunc orig_getattro = nullptr;
    setattrofunc orig_setattro = nullptr;

    PyObject* slot_names[abi::SWAR_MAX_SLOTS]{}; // Owned interned PyUnicode* keys
    PyObject* type_weakref = nullptr;            // Owned weakref to `exact_type`
    PyObject* watched_tp_dict = nullptr;         // Non-owning `tp->tp_dict` key in dict_to_shape
    std::unique_ptr<SwarLiveTracker> live_tracker;

    SwarShapeDescriptor() noexcept;
    ~SwarShapeDescriptor() noexcept;

    [[nodiscard]] int32_t find_slot(PyObject* name) const noexcept;
};

struct SwarInspectInfo {
    bool is_swar_type = false;
    bool is_swar_instance = false;
    bool inline_active = false;
    bool dct8_manual = false;
    bool has_managed_dict = false;
    bool gc_tracked = false;
    uint32_t shape_id = 0;
    uint32_t fast_gate = 0;
    uint8_t num_slots = 0;
    uint8_t dv_embedded = 0;
    uint8_t dv_valid = 0;
    uint64_t slot_tags = 0;
};

/** Register an eligible heap class `tp` with `1 <= num_slots <= 30` explicit slot names. */
[[nodiscard]] bool register_type_with_slots(
    PyTypeObject* tp, PyObject* const* slot_names, uint8_t num_slots,
    bool pure_scalar_hint = false) noexcept;

/** Register an eligible heap class `tp` by inspecting `tp->ht_cached_keys` (1..30 slots). */
[[nodiscard]] bool register_type(PyTypeObject* tp, bool pure_scalar_hint = false) noexcept;

/** Fast O(1) lookup of SWAR shape descriptor for `tp` (`nullptr` if not SWAR-registered). */
[[nodiscard]] const SwarShapeDescriptor* lookup_shape(PyTypeObject* tp) noexcept;

/** Owning lookup keeping `SwarShapeDescriptor` alive across type unload (for `IcRecipe`/PICs). */
[[nodiscard]] std::shared_ptr<const SwarShapeDescriptor> lookup_shape_shared(
    PyTypeObject* tp) noexcept;

/** Return true iff `tp->tp_getattro` is still V16's unoverridden SWAR getattro hook. */
[[nodiscard]] bool has_swar_getattro(PyTypeObject* tp) noexcept;

/** Return true iff `tp->tp_setattro` is still V16's unoverridden SWAR setattro hook. */
[[nodiscard]] bool has_swar_setattro(PyTypeObject* tp) noexcept;

/** Return true iff `self` is a SWAR-layout instance of `shape->exact_type`. */
[[nodiscard]] bool is_swar_instance(
    const PyObject* self, const SwarShapeDescriptor* shape) noexcept;

/**
 * Return true iff none of `shape`'s slot names are shadowed by class attributes/descriptors on `tp`
 * (cached via `shape->unshadowed_tp_ver` against `tp->tp_version_tag`).
 */
[[nodiscard]] bool is_shape_unshadowed(
    PyTypeObject* tp, const SwarShapeDescriptor* shape) noexcept;

/**
 * Read slot `slot_idx` returning a borrowed `PyObject*` on GIL `PyObj` hit, or parking any
 * newly boxed / 3.15t owned reference into `*fallback_slot` (or returning `nullptr` + `out_miss=true`
 * if fallback to `PyObject_GetAttr` is required).
 */
[[nodiscard]] PyObject* read_slot_for_pic(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx,
    PyObject** fallback_slot, bool& out_miss) noexcept;

/**
 * Write a Python object into SWAR slot `slot_idx` (auto-unboxes exact `int64`/`float64`,
 * preserves `bool` as `PyObj`, and immediately `PyObject_GC_Track`s on any `PyObject_IS_GC` val).
 * Returns `1` on SWAR store, `0` on error, `-1` if materialized/dirty fallback needed.
 */
[[nodiscard]] int write_slot_obj(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx, PyObject* val) noexcept;

/** Write an unboxed `double` directly into SWAR slot `slot_idx` (zero allocation!). */
[[nodiscard]] int write_slot_f64(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx, double val) noexcept;

/** Write an unboxed `int64_t` directly into SWAR slot `slot_idx` (zero allocation!). */
[[nodiscard]] int write_slot_i64(
    PyObject* self, const SwarShapeDescriptor* shape, uint16_t slot_idx, int64_t val) noexcept;

/** Return true iff SWAR instance `self` definitely has NO instance attribute shadowing `name`. */
[[nodiscard]] bool instance_slot_unshadowed(
    PyObject* self, const SwarShapeDescriptor* shape, int32_t slot_idx) noexcept;

/** Inspect internal SWAR state of an arbitrary Python object (for testing / diagnostics). */
[[nodiscard]] SwarInspectInfo inspect_object(PyObject* obj) noexcept;

} // namespace v16::swar
