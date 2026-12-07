// SPDX-License-Identifier: MIT
#pragma once

/**
 * `SpeculativeEnv` M1/M2 constant-folding, setter desugaring, and unboxed local dict runtime.
 *
 * Hides:
 *   - M1: 2-hop watched quasiconstant lookup across exact `dict`, `mappingproxy`, `tuple`,
 *     and zero-watcher CPython 3.15 `PyFrozenDict_CheckExact` (`Py_BEGIN_CRITICAL_SECTION` +
 *     `PyDict_GetItemRef` routed through `WatcherGraph::watched_dict_lookup`);
 *   - `CompileBudget` anti-thrash tracking blacklisting mutable dicts after 2 invalidations;
 *   - M2: Monomorphic `STORE_ATTR` custom `__setattr__` / `property.fset` detection and
 *     bounded depth-<=2 inlining + `object.__setattr__(self, const_name, val)` -> `StoreSlot`;
 *   - Local non-escaping Python `dict` unboxing onto `stria::ordered_map` preserving exact
 *     Python insertion order and exact reference counts across returns and exception unwinds.
 *
 * Caller contract:
 *   Compile-time M1/M2 queries run on an attached Python thread inside a `PendingCompileWatch`
 *   transaction and record all watched dict keys, types, and functions into `CompiledPyUnit`.
 *   Runtime `v16_rt_ldict_*` helpers are called from lowered `MidSsa` code and cleaned up on
 *   all normal and exceptional exit edges via `v16_rt_ldict_destroy`.
 *
 * Failure semantics:
 *   All compile-time queries fail closed (returning `ok == false`) with Python error cleared;
 *   runtime helpers return `0` / `nullptr` with active Python exception on OOM or KeyError.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#include <cstddef>
#include <cstdint>

#include "mid_ssa.hpp"

namespace v16 {

struct QuasiConstResult {
    bool ok = false;
    bool zero_watcher = false; // True for `frozendict` / `tuple` / immortal constants
    PyObject* value = nullptr; // Strong ref if `ok == true` (caller must `Py_DECREF` or keep)
};

struct SetterDesugarInfo {
    bool ok = false;
    bool is_property_fset = false;
    PyFunctionObject* setter_fn = nullptr; // Borrowed (pinned via `unit.owned_py_refs`)
    PyTypeObject* owner_tp = nullptr;
};

struct SpecAttrLayout {
    bool found = false;
    bool is_slot = false;
    bool can_store = false;
    uint16_t slot_idx = 0;
    int32_t offset = 0;
};

/** M1: Record a mutable-dict invalidation hit and forget on dict dealloc. */
void spec_budget_note_dict_invalidation(PyObject* d) noexcept;
void spec_budget_forget_dict(PyObject* d) noexcept;

/** M1: 2-hop watched lookup `container[k1][k2]` or `tuple[const_idx]` on immutable leaves. */
[[nodiscard]] QuasiConstResult spec_resolve_quasiconst_subscr(
    PyObject* container, PyObject* key, CompiledPyUnit& unit) noexcept;

/** M1: Return true iff `val` is an immutable leaf safe to fold without heap aliasing. */
[[nodiscard]] bool spec_is_foldable_leaf(PyObject* val) noexcept;

/** M2: Detect monomorphic custom `__setattr__` or `property.fset` eligible for depth-<=2 inline. */
[[nodiscard]] SetterDesugarInfo spec_detect_setter_desugar(
    PyTypeObject* tp, PyObject* attr_name, int inline_depth, CompiledPyUnit& unit) noexcept;

/** M2: Return true iff `(recv, attr_name)` represents `object.__setattr__`. */
[[nodiscard]] bool spec_is_object_setattr(PyObject* fn_obj) noexcept;

/** Resolve attribute layout safely via `WatcherGraph::watch_before_read_type`. */
[[nodiscard]] SpecAttrLayout spec_resolve_attr_layout(
    PyTypeObject* tp, PyObject* attr_name, CompiledPyUnit* unit = nullptr) noexcept;

/** Inspect `tp` for Stadler PEA / SROA class eligibility (`__slots__` or inline values). */
[[nodiscard]] bool spec_inspect_virtual_schema(
    PyTypeObject* tp, VirtualSchema& out_schema, CompiledPyUnit* unit = nullptr) noexcept;

/** Return true iff `fn` is safe to inline into `MidSsa` at `next_depth`. */
[[nodiscard]] bool spec_can_inline_callee(
    PyFunctionObject* fn, PyCodeObject* co, int next_depth) noexcept;

} // namespace v16

extern "C" {

// ----------------------------------------------------------------------------
// Unboxed Local Dict Runtime (`stria::ordered_map`, Python insertion-ordered!)
// ----------------------------------------------------------------------------
struct V16LocalDict;

struct V16LocalDictIterState {
    uint64_t iter_buf[4];
    uint64_t init_ver;
    int64_t k0;
    int64_t k1;
    int64_t val_raw;
};

V16LocalDict* v16_rt_ldict_new(int64_t kind) noexcept;
void v16_rt_ldict_destroy(V16LocalDict* d) noexcept;
int64_t v16_rt_ldict_len(const V16LocalDict* d) noexcept;
int64_t v16_rt_ldict_iter_init(const V16LocalDict* d, V16LocalDictIterState* st) noexcept;

// PairI64 -> I64 (`dict_event_group`: active, grouped, window!)
int64_t v16_rt_ldict_pair_i64_get(
    const V16LocalDict* d, int64_t k0, int64_t k1, int64_t def_val, int64_t* found_out) noexcept;
int64_t v16_rt_ldict_pair_i64_set(V16LocalDict* d, int64_t k0, int64_t k1, int64_t val) noexcept;
int64_t v16_rt_ldict_pair_i64_pop(
    V16LocalDict* d, int64_t k0, int64_t k1, int64_t def_val, int64_t* found_out) noexcept;
int64_t v16_rt_ldict_pair_i64_contains(const V16LocalDict* d, int64_t k0, int64_t k1) noexcept;
int64_t v16_rt_ldict_pair_i64_del(V16LocalDict* d, int64_t k0, int64_t k1) noexcept;
int64_t v16_rt_ldict_pair_i64_next(const V16LocalDict* d, V16LocalDictIterState* st) noexcept;

// PairI64 -> Owned PyObject* (`midi_smf_roundtrip`: active[(ch, pitch)] -> list!)
PyObject* v16_rt_ldict_pair_obj_get(
    const V16LocalDict* d, int64_t k0, int64_t k1, PyObject* def_obj) noexcept;
int64_t v16_rt_ldict_pair_obj_set(
    V16LocalDict* d, int64_t k0, int64_t k1, PyObject* val) noexcept;
int64_t v16_rt_ldict_pair_obj_del(V16LocalDict* d, int64_t k0, int64_t k1) noexcept;

// I64 -> I64
int64_t v16_rt_ldict_i64_get(
    const V16LocalDict* d, int64_t k, int64_t def_val, int64_t* found_out) noexcept;
int64_t v16_rt_ldict_i64_set(V16LocalDict* d, int64_t k, int64_t val) noexcept;
int64_t v16_rt_ldict_i64_pop(
    V16LocalDict* d, int64_t k, int64_t def_val, int64_t* found_out) noexcept;
int64_t v16_rt_ldict_i64_contains(const V16LocalDict* d, int64_t k) noexcept;
int64_t v16_rt_ldict_i64_del(V16LocalDict* d, int64_t k) noexcept;
int64_t v16_rt_ldict_i64_next(const V16LocalDict* d, V16LocalDictIterState* st) noexcept;

// I64 -> Owned PyObject*
PyObject* v16_rt_ldict_i64_obj_get(const V16LocalDict* d, int64_t k, PyObject* def_obj) noexcept;
int64_t v16_rt_ldict_i64_obj_set(V16LocalDict* d, int64_t k, PyObject* val) noexcept;
int64_t v16_rt_ldict_i64_obj_del(V16LocalDict* d, int64_t k) noexcept;

PyObject* v16_rt_ldict_materialize(const V16LocalDict* d) noexcept;

// 2-Phase OOM-safe Stadler PEA HeapifyOp helper
PyObject* v16_rt_heapify_obj(
    PyTypeObject* tp, PyObject* const* names, PyObject* const* fields, int64_t k) noexcept;

// Additional CPython 3.15 helpers for try/except, DELETE_SUBSCR, MAKE_FUNCTION, and generic unary ops
PyObject* v16_rt_unary_neg(PyObject* a) noexcept;
PyObject* v16_rt_unary_inv(PyObject* a) noexcept;
int64_t v16_rt_del_subscr(PyObject* c, PyObject* k) noexcept;
int64_t v16_rt_del_attr(PyObject* o, PyObject* name) noexcept;
PyObject* v16_rt_make_function(PyObject* code_obj, PyObject* globals) noexcept;
PyObject* v16_rt_list_pop_last(PyObject* lst) noexcept;
PyObject* v16_rt_list_pop_idx(PyObject* lst, int64_t idx) noexcept;
int64_t v16_rt_bytearray_append(PyObject* ba, int64_t byte_val) noexcept;
int64_t v16_rt_list_sort(PyObject* lst_o, PyObject* key_o, PyObject* rev_o) noexcept;
int64_t v16_rt_dealloc_cold(PyObject* o) noexcept;

} // extern "C"
