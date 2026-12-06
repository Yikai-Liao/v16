#pragma once

/**
 * Single-authority CPython 3.15 / 3.15t (`Py_GIL_DISABLED`) ABI layout and SWAR constants.
 *
 * Hides build-mode layout differences between GIL CPython 3.15 and free-threaded CPython 3.15t
 * behind typed `constexpr` byte offsets and SWAR tag definitions, verified at compile time via
 * `static_assert(offsetof(...))`.
 *
 * Caller contract:
 *   Include this header in any `_v16` translation unit needing CPython object field offsets or
 *   SWAR geometry. Define `Py_BUILD_CORE` before `<Python.h>` in TUs that also require internal
 *   `PyDictValues` / `MANAGED_*_OFFSET` verification (verified unconditionally by runtime TUs).
 *
 * Failure semantics:
 *   Any ABI drift across CPython 3.15+ minor/free-threaded builds fails compilation immediately
 *   via `static_assert`.
 */

#ifndef PY_SSIZE_T_CLEAN
#define PY_SSIZE_T_CLEAN
#endif
#include <Python.h>

#if defined(Py_BUILD_CORE)
#include <internal/pycore_dict.h>
#include <internal/pycore_function.h>
#include <internal/pycore_object.h>
#endif

#include <cstddef>
#include <cstdint>

namespace v16::abi {

static_assert(PY_VERSION_HEX >= 0x030F0000, "V16 requires CPython 3.15+");
static_assert(sizeof(void*) == 8, "V16 targets 64-bit platforms only");

#if defined(Py_GIL_DISABLED)
inline constexpr bool IS_FREE_THREADED = true;
#else
inline constexpr bool IS_FREE_THREADED = false;
#endif

// ----------------------------------------------------------------------------
// Core PyObject / PyVarObject / PreHeader geometry (48 B unified SWAR prefix!)
// ----------------------------------------------------------------------------
inline constexpr int32_t PYOBJECT_SIZE = static_cast<int32_t>(sizeof(PyObject));
inline constexpr int32_t PYOBJECT_TYPE_OFF = static_cast<int32_t>(offsetof(PyObject, ob_type));
inline constexpr int32_t PYVAR_SIZE_OFF = static_cast<int32_t>(offsetof(PyVarObject, ob_size));

#if defined(Py_GIL_DISABLED)
inline constexpr int32_t PYOBJECT_TID_OFF = static_cast<int32_t>(offsetof(PyObject, ob_tid));
inline constexpr int32_t PYOBJECT_MUTEX_OFF = static_cast<int32_t>(offsetof(PyObject, ob_mutex));
inline constexpr int32_t PYOBJECT_REF_LOCAL_OFF = static_cast<int32_t>(offsetof(PyObject, ob_ref_local));
inline constexpr int32_t PYOBJECT_REF_SHARED_OFF = static_cast<int32_t>(offsetof(PyObject, ob_ref_shared));
inline constexpr int32_t MANAGED_DICT_OFF = -8;
inline constexpr int32_t MANAGED_WEAKREF_OFF = -16;
inline constexpr int32_t PREHEADER_BYTES = 16;

static_assert(PYOBJECT_SIZE == 32, "CPython 3.15t PyObject must be 32 bytes");
static_assert(PYOBJECT_TID_OFF == 0, "CPython 3.15t ob_tid offset drift");
static_assert(PYOBJECT_MUTEX_OFF == 10, "CPython 3.15t ob_mutex offset drift");
static_assert(PYOBJECT_REF_LOCAL_OFF == 12, "CPython 3.15t ob_ref_local offset drift");
static_assert(PYOBJECT_REF_SHARED_OFF == 16, "CPython 3.15t ob_ref_shared offset drift");
static_assert(PYOBJECT_TYPE_OFF == 24, "CPython 3.15t ob_type offset drift");
static_assert(PYVAR_SIZE_OFF == 32, "CPython 3.15t ob_size offset drift");
#else
inline constexpr int32_t PYOBJECT_REFCNT_OFF = static_cast<int32_t>(offsetof(PyObject, ob_refcnt));
inline constexpr int32_t MANAGED_DICT_OFF = -24;
inline constexpr int32_t MANAGED_WEAKREF_OFF = -32;
inline constexpr int32_t PREHEADER_BYTES = 32;

static_assert(PYOBJECT_SIZE == 16, "CPython 3.15 GIL PyObject must be 16 bytes");
static_assert(PYOBJECT_REFCNT_OFF == 0, "CPython 3.15 GIL ob_refcnt offset drift");
static_assert(PYOBJECT_TYPE_OFF == 8, "CPython 3.15 GIL ob_type offset drift");
static_assert(PYVAR_SIZE_OFF == 16, "CPython 3.15 GIL ob_size offset drift");
#if !PY_BIG_ENDIAN
static_assert(sizeof(PyObject::ob_refcnt) == 4, "CPython 3.15 GIL 64-bit ob_refcnt must be 4 bytes");
static_assert(_Py_IMMORTAL_MINIMUM_REFCNT == (1ULL << 31), "CPython 3.15 immortal refcnt threshold drift");
#endif
#endif

// ----------------------------------------------------------------------------
// PyTypeObject, PyThreadState, PyFloatObject, PyLongObject, Containers, Func
// ----------------------------------------------------------------------------
inline constexpr int32_t PYTYPE_BASICSIZE_OFF = static_cast<int32_t>(offsetof(PyTypeObject, tp_basicsize));
inline constexpr int32_t PYTYPE_FLAGS_OFF = static_cast<int32_t>(offsetof(PyTypeObject, tp_flags));
inline constexpr int32_t PYTYPE_VERSION_TAG_OFF = static_cast<int32_t>(offsetof(PyTypeObject, tp_version_tag));
inline constexpr int32_t PYTYPE_GETATTRO_OFF = static_cast<int32_t>(offsetof(PyTypeObject, tp_getattro));
inline constexpr int32_t PYHEAPTYPE_CACHED_KEYS_OFF = static_cast<int32_t>(offsetof(PyHeapTypeObject, ht_cached_keys));

inline constexpr int32_t PYTSTATE_EVAL_BREAKER_OFF = static_cast<int32_t>(offsetof(PyThreadState, eval_breaker));

inline constexpr int32_t PYFLOAT_FVAL_OFF = static_cast<int32_t>(offsetof(PyFloatObject, ob_fval));

inline constexpr int32_t PYLONG_LV_TAG_OFF = static_cast<int32_t>(offsetof(PyLongObject, long_value.lv_tag));
inline constexpr int32_t PYLONG_OB_DIGIT_OFF = static_cast<int32_t>(offsetof(PyLongObject, long_value.ob_digit));
inline constexpr int32_t PYLONG_DIGIT_SIZE = static_cast<int32_t>(sizeof(digit));

inline constexpr int32_t PYLIST_ITEM_OFF = static_cast<int32_t>(offsetof(PyListObject, ob_item));
inline constexpr int32_t PYTUPLE_ITEM_OFF = static_cast<int32_t>(offsetof(PyTupleObject, ob_item));
inline constexpr int32_t PYBYTES_SVAL_OFF = static_cast<int32_t>(offsetof(PyBytesObject, ob_sval));
inline constexpr int32_t PYBYTEARRAY_START_OFF = static_cast<int32_t>(offsetof(PyByteArrayObject, ob_start));
inline constexpr int32_t PYARRAY_ITEM_OFF = PYVAR_SIZE_OFF + 8;
inline constexpr int32_t PYARRAY_DESCR_OFF = PYVAR_SIZE_OFF + 24;

inline constexpr int32_t PYFUNC_GLOBALS_OFF = static_cast<int32_t>(offsetof(PyFunctionObject, func_globals));
inline constexpr int32_t PYFUNC_BUILTINS_OFF = static_cast<int32_t>(offsetof(PyFunctionObject, func_builtins));
inline constexpr int32_t PYFUNC_CODE_OFF = static_cast<int32_t>(offsetof(PyFunctionObject, func_code));
inline constexpr int32_t PYFUNC_VECTORCALL_OFF = static_cast<int32_t>(offsetof(PyFunctionObject, vectorcall));
inline constexpr int32_t PYFUNC_VERSION_OFF = static_cast<int32_t>(offsetof(PyFunctionObject, func_version));
inline constexpr uint32_t FUNC_VERSION_UNSET_VAL = 0u;

static_assert(PYFLOAT_FVAL_OFF == PYOBJECT_SIZE, "PyFloatObject::ob_fval offset drift");
static_assert(PYLONG_LV_TAG_OFF == PYOBJECT_SIZE, "PyLongObject::lv_tag offset drift");
static_assert(PYLONG_OB_DIGIT_OFF == PYOBJECT_SIZE + 8, "PyLongObject::ob_digit offset drift");
static_assert(PYLONG_DIGIT_SIZE == 4, "CPython 3.15 PyLong digit must be 32-bit");
static_assert(PYLIST_ITEM_OFF == PYVAR_SIZE_OFF + 8, "PyListObject::ob_item offset drift");
static_assert(PYTUPLE_ITEM_OFF == PYVAR_SIZE_OFF + 16, "PyTupleObject::ob_item offset drift");
static_assert(PYARRAY_ITEM_OFF == static_cast<int32_t>(sizeof(PyVarObject)), "arrayobject::ob_item offset drift");
static_assert(PYARRAY_DESCR_OFF == static_cast<int32_t>(sizeof(PyVarObject) + 16), "arrayobject::ob_descr offset drift");
static_assert(PYTYPE_BASICSIZE_OFF == PYVAR_SIZE_OFF + 16, "PyTypeObject::tp_basicsize offset drift");
static_assert(PYTYPE_GETATTRO_OFF >= PYTYPE_BASICSIZE_OFF, "PyTypeObject::tp_getattro offset drift");
static_assert(PYHEAPTYPE_CACHED_KEYS_OFF >= static_cast<int32_t>(sizeof(PyTypeObject)), "PyHeapTypeObject::ht_cached_keys offset drift");
static_assert(PYTSTATE_EVAL_BREAKER_OFF >= 0, "PyThreadState::eval_breaker must be addressable");
static_assert(PYFUNC_BUILTINS_OFF == PYFUNC_GLOBALS_OFF + 8, "PyFunctionObject::func_builtins offset drift");
static_assert(PYFUNC_VECTORCALL_OFF >= PYOBJECT_SIZE, "PyFunctionObject::vectorcall offset drift");

// ----------------------------------------------------------------------------
// PyDictValues inline-values layout (cross-checked when Py_BUILD_CORE active)
// ----------------------------------------------------------------------------
inline constexpr int32_t PYDICTV_CAPACITY_OFF = 0;
inline constexpr int32_t PYDICTV_SIZE_OFF = 1;
inline constexpr int32_t PYDICTV_EMBEDDED_OFF = 2;
inline constexpr int32_t PYDICTV_VALID_OFF = 3;
inline constexpr int32_t PYDICTV_VALUES_OFF = 8;

#if defined(Py_BUILD_CORE)
static_assert(sizeof(PyDictKeysObject::dk_nentries) == 8, "PyDictKeysObject::dk_nentries must be 64-bit");
static_assert(offsetof(PyDictValues, capacity) == PYDICTV_CAPACITY_OFF, "PyDictValues::capacity offset drift");
static_assert(offsetof(PyDictValues, size) == PYDICTV_SIZE_OFF, "PyDictValues::size offset drift");
static_assert(offsetof(PyDictValues, embedded) == PYDICTV_EMBEDDED_OFF, "PyDictValues::embedded offset drift");
static_assert(offsetof(PyDictValues, valid) == PYDICTV_VALID_OFF, "PyDictValues::valid offset drift");
static_assert(offsetof(PyDictValues, values) == PYDICTV_VALUES_OFF, "PyDictValues::values offset drift");
static_assert(MANAGED_DICT_OFFSET == MANAGED_DICT_OFF, "MANAGED_DICT_OFFSET drift");
static_assert(MANAGED_WEAKREF_OFFSET == MANAGED_WEAKREF_OFF, "MANAGED_WEAKREF_OFFSET drift");
static_assert(-MANAGED_WEAKREF_OFFSET == PREHEADER_BYTES, "PreHeader byte size drift");
static_assert(FUNC_VERSION_UNSET == FUNC_VERSION_UNSET_VAL, "FUNC_VERSION_UNSET drift");
#endif

// ----------------------------------------------------------------------------
// V16 48 B SWAR_UNIFIED_RC Object Bridge Constants (identical across GIL 3.15 & 3.15t!)
// ----------------------------------------------------------------------------
enum class SwarTag : uint8_t {
    Empty = 0,
    Int64 = 1,
    Float64 = 2,
    PyObj = 3,
};

inline constexpr uint8_t SWAR_FLAG_NONE = 0u;
inline constexpr uint8_t SWAR_FLAG_INLINE_ACTIVE = 1u << 0; // 1 = raw_slots active; 0 = materialized
inline constexpr uint8_t SWAR_FLAG_DCT8_MANUAL = 1u << 1;   // 1 = allocated via swar_raw_alloc

struct alignas(8) SwarHeader {
    uint8_t num_slots = 0;   // +0 (1..30; reuses PyDictValues::capacity while dv_valid == 0)
    uint8_t swar_flags = 0;  // +1 (SwarFlags bitmask; reuses PyDictValues::size while dv_valid == 0)
    uint8_t dv_embedded = 0; // +2 (0x56 magic for SWAR; reuses PyDictValues::embedded)
    uint8_t dv_valid = 0;    // +3 (always 0 so CPython inline-values fast paths bail to tp_getattro)
    uint32_t fast_gate = 0;  // +4..+7 (0 on stock/subclass/materialized; shape_id when active)
};

inline constexpr uint8_t SWAR_EMBEDDED_MAGIC = 0x56u;
inline constexpr int32_t SWAR_PREFIX_BYTES = PREHEADER_BYTES + PYOBJECT_SIZE;
inline constexpr int32_t SWAR_HEADER_OFFSET = 48;
inline constexpr int32_t SWAR_SLOT_TAGS_OFFSET = 56;
inline constexpr int32_t SWAR_RAW_SLOTS_OFFSET = 64;
inline constexpr uint32_t SWAR_MAX_SLOTS = 30u; // Matches CPython 3.15 SHARED_KEYS_MAX_SIZE
inline constexpr uint64_t SWAR_EVEN_BIT_MASK = 0x5555555555555555ULL;

/** 3-instruction SWAR bitmask identifying slots with `SwarTag::PyObj` (`0b11`) at even bit `2*i`. */
[[nodiscard]] inline constexpr uint64_t swar_pyobj_even_bits(uint64_t slot_tags) noexcept {
    return slot_tags & (slot_tags >> 1u) & SWAR_EVEN_BIT_MASK;
}

[[nodiscard]] inline constexpr SwarTag swar_get_tag(uint64_t slot_tags, uint32_t slot_idx) noexcept {
    return static_cast<SwarTag>((slot_tags >> (2u * slot_idx)) & 0b11ULL);
}

[[nodiscard]] inline constexpr uint64_t swar_set_tag(
    uint64_t slot_tags, uint32_t slot_idx, SwarTag tag) noexcept {
    const uint32_t shift = 2u * slot_idx;
    return (slot_tags & ~(0b11ULL << shift)) | (static_cast<uint64_t>(tag) << shift);
}

static_assert(SWAR_PREFIX_BYTES == 48, "PreHeader + PyObject must be 48 bytes across GIL 3.15 and 3.15t");
static_assert(sizeof(SwarHeader) == 8, "SwarHeader must be exactly 8 bytes");
static_assert(offsetof(SwarHeader, num_slots) == PYDICTV_CAPACITY_OFF, "SwarHeader::num_slots must align with PyDictValues::capacity");
static_assert(offsetof(SwarHeader, swar_flags) == PYDICTV_SIZE_OFF, "SwarHeader::swar_flags must align with PyDictValues::size");
static_assert(offsetof(SwarHeader, dv_embedded) == PYDICTV_EMBEDDED_OFF, "SwarHeader::dv_embedded must align with PyDictValues::embedded");
static_assert(offsetof(SwarHeader, dv_valid) == PYDICTV_VALID_OFF, "SwarHeader::dv_valid must align with PyDictValues::valid");
static_assert(offsetof(SwarHeader, fast_gate) == 4, "SwarHeader::fast_gate must sit in bytes +4..+7");
static_assert(SWAR_HEADER_OFFSET + static_cast<int32_t>(sizeof(SwarHeader)) == SWAR_SLOT_TAGS_OFFSET);
static_assert(SWAR_SLOT_TAGS_OFFSET + static_cast<int32_t>(sizeof(uint64_t)) == SWAR_RAW_SLOTS_OFFSET);
static_assert(SWAR_MAX_SLOTS * 2u <= 64u, "2-bit tags for SWAR_MAX_SLOTS must fit in uint64_t");

} // namespace v16::abi
