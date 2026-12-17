// SPDX-License-Identifier: MIT
// SOLE `Py_BUILD_CORE` translation unit in V16.
// All `<internal/pycore_*.h>` dependencies and ABI `static_assert`s are quarantined here.
#define PY_SSIZE_T_CLEAN
#if !defined(V16_PURE_PUBLIC_FALLBACK)
#define Py_BUILD_CORE // SOLE_CORE_ISLAND
#endif

#include "runtime/island.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include <Python.h>
#include <frameobject.h>

#if !defined(V16_PURE_PUBLIC_FALLBACK)
#include "cpython_core_island.hpp"
#include <opcode_ids.h>
#include <structmember.h>
#include <internal/pycore_ceval.h>
#include <internal/pycore_code.h>
#include <internal/pycore_dict.h>
#include <internal/pycore_frame.h>
#include <internal/pycore_function.h>
#include <internal/pycore_instruments.h>
#include <internal/pycore_interp.h>
#include <internal/pycore_interpframe.h>
#include <internal/pycore_object.h>
#include <internal/pycore_opcode_utils.h>
#define NEED_OPCODE_METADATA
#include <internal/pycore_opcode_metadata.h>

#include "v16/abi_layout.hpp"

namespace v16::core {

bool append_compiled_traceback(PyCodeObject* co, PyObject* globals,
                               int lasti_byte_offset, int lineno) noexcept {
    if (!co || !globals || PyErr_Occurred() == nullptr) return false;
    PyThreadState* ts = PyThreadState_GetUnchecked();
    if (!ts) return false;
    PyObject* active_exc = PyErr_GetRaisedException();
    if (!active_exc) return false;
    PyFrameObject* frame = PyFrame_New(ts, co, globals, nullptr);
    if (!frame) { PyErr_Clear(); PyErr_SetRaisedException(active_exc); return false; }
    _PyInterpreterFrame* iframe = frame->f_frame;
    const Py_ssize_t n = Py_SIZE(co);
    int offset = lasti_byte_offset;
    if (lineno > 0 && n > 0) {
        CoreLineCursor cursor{};
        line_cursor_init(co, cursor);
        for (Py_ssize_t i = 0; i < n; ++i) {
            const int byte_offset = static_cast<int>(i * sizeof(_Py_CODEUNIT));
            if (line_cursor_advance(cursor, byte_offset, 0) == static_cast<uint32_t>(lineno)) {
                offset = byte_offset;
                break;
            }
        }
    }
    Py_ssize_t idx = offset >= 0 ? offset / static_cast<int>(sizeof(_Py_CODEUNIT)) : 0;
    if (n > 0 && idx >= n) idx = n - 1;
    iframe->instr_ptr = _PyCode_CODE(co) + idx;
    PyErr_SetRaisedException(active_exc);
    const int rc = PyTraceBack_Here(frame);
    Py_DECREF(frame);
    return rc == 0;
}

static_assert(sizeof(_Py_CODEUNIT) == sizeof(CoreCodeUnit), "_Py_CODEUNIT size drift");
static_assert(offsetof(_Py_CODEUNIT, op.code) == offsetof(CoreCodeUnit, code), "_Py_CODEUNIT::code drift");
static_assert(offsetof(_Py_CODEUNIT, op.arg) == offsetof(CoreCodeUnit, arg), "_Py_CODEUNIT::arg drift");
static_assert(sizeof(PyCodeAddressRange) <= sizeof(CoreLineCursor::opaque),
              "CoreLineCursor opaque storage too small for PyCodeAddressRange");
static_assert(alignof(PyCodeAddressRange) <= alignof(CoreLineCursor),
              "CoreLineCursor alignment insufficient for PyCodeAddressRange");
static_assert(abi::SWAR_MAX_SLOTS == SHARED_KEYS_MAX_SIZE,
              "SWAR_MAX_SLOTS must strictly match CPython SHARED_KEYS_MAX_SIZE (30)");
#if defined(Py_GIL_DISABLED)
static_assert(sizeof(PyMutex) == 1u, "CPython 3.15t PyMutex must be 1 byte");
static_assert(offsetof(PyMutex, _bits) == 0u, "CPython 3.15t PyMutex::_bits must be at +0");
#endif

namespace {
inline PyDictKeysObject* unicode_inline_keys(PyTypeObject* tp) noexcept {
    constexpr unsigned long flags = Py_TPFLAGS_INLINE_VALUES | Py_TPFLAGS_HEAPTYPE;
    if (!tp || (PyType_GetFlags(tp) & flags) != flags) return nullptr;
    PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
    return (dk && DK_IS_UNICODE(dk)) ? dk : nullptr;
}
inline bool unicode_key_matches(PyObject* key, PyObject* name) noexcept {
    if (!key || !name) return false;
    return key == name || (PyUnicode_CheckExact(key) && PyUnicode_Check(name) &&
                           PyUnicode_Compare(key, name) == 0);
}
inline int32_t find_inline_key(PyDictKeysObject* dk, PyObject* name, Py_ssize_t limit) noexcept {
    PyDictUnicodeEntry* e = DK_UNICODE_ENTRIES(dk);
    const Py_ssize_t n = dk->dk_nentries < limit ? dk->dk_nentries : limit;
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (unicode_key_matches(e[i].me_key, name)) return static_cast<int32_t>(i);
    }
    return -1;
}
inline bool dict_lacks_attr_consume(PyObject* dict, PyObject* name) noexcept {
    if (!dict) return true;
    PyObject* val = nullptr;
    const int rc = PyDict_GetItemRef(dict, name, &val);
    Py_DECREF(dict);
    if (rc != 0) { Py_XDECREF(val); PyErr_Clear(); }
    return rc == 0;
}
inline PyDictValues* valid_unmaterialized_dv(PyObject* obj, PyTypeObject* tp) noexcept {
    if (!obj || !tp || _PyObject_GetManagedDict(obj) != nullptr) return nullptr;
    auto* dv = reinterpret_cast<PyDictValues*>(reinterpret_cast<char*>(obj) + tp->tp_basicsize);
    return dv->valid ? dv : nullptr;
}
inline void assign_inline_slot(
    PyDictValues* dv, PyObject** sp, Py_ssize_t idx, PyObject* owned_val) noexcept {
    if (PyObject* old = std::exchange(*sp, owned_val)) Py_DECREF(old);
    else _PyDictValues_AddToInsertionOrder(dv, idx);
}
} // namespace

const CoreCodeUnit* code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept {
    if (!co) {
        out_len = 0;
        return nullptr;
    }
    out_len = Py_SIZE(co);
    return reinterpret_cast<const CoreCodeUnit*>(_PyCode_CODE(co));
}

const uint8_t* opcode_deopt_table() noexcept { return _PyOpcode_Deopt; }

const uint8_t* opcode_caches_table() noexcept { return _PyOpcode_Caches; }

void line_cursor_init(PyCodeObject* co, CoreLineCursor& cur) noexcept {
    cur.valid = 0u;
    cur.ar_start = 0;
    cur.ar_end = 0;
    cur.ar_line = 0;
    if (!co) return;
    auto* lr = reinterpret_cast<PyCodeAddressRange*>(cur.opaque);
    std::memset(lr, 0, sizeof(PyCodeAddressRange));
    _PyCode_InitAddressRange(co, lr);
    if (_PyLineTable_NextAddressRange(lr) != 0) {
        cur.valid = 1u;
        cur.ar_start = lr->ar_start;
        cur.ar_end = lr->ar_end;
        cur.ar_line = lr->ar_line;
    }
}

uint32_t line_cursor_advance(
    CoreLineCursor& cur, int32_t byte_off, int32_t fallback_line) noexcept {
    auto* lr = reinterpret_cast<PyCodeAddressRange*>(cur.opaque);
    while (cur.valid != 0u && cur.ar_end <= byte_off) {
        if (_PyLineTable_NextAddressRange(lr) != 0) {
            cur.ar_start = lr->ar_start;
            cur.ar_end = lr->ar_end;
            cur.ar_line = lr->ar_line;
        } else {
            cur.valid = 0u;
        }
    }
    const int32_t rln =
        (cur.valid != 0u && cur.ar_start <= byte_off && cur.ar_line > 0) ? cur.ar_line : fallback_line;
    return static_cast<uint32_t>(rln > 0 ? rln : 0);
}

CoreIcAttrHint read_ic_attr(uint8_t raw_op, const CoreCodeUnit* cache_ptr) noexcept {
    if (!cache_ptr) return {};
    if (raw_op != LOAD_ATTR_SLOT && raw_op != STORE_ATTR_SLOT &&
        raw_op != LOAD_ATTR_INSTANCE_VALUE && raw_op != STORE_ATTR_INSTANCE_VALUE) {
        return {};
    }
    const auto* ac = reinterpret_cast<const _PyAttrCache*>(cache_ptr);
    uint32_t ver = 0;
    std::memcpy(&ver, ac->version, 4u);
    if (ver == 0u) return {};
    const bool is_slot = (raw_op == LOAD_ATTR_SLOT || raw_op == STORE_ATTR_SLOT);
    return CoreIcAttrHint{true, is_slot, ver, static_cast<int32_t>(ac->index)};
}

CoreIcMethHint read_ic_method(uint8_t raw_op, const CoreCodeUnit* cache_ptr) noexcept {
    if (!cache_ptr) return {};
    if (raw_op != LOAD_ATTR_METHOD_WITH_VALUES && raw_op != LOAD_ATTR_METHOD_NO_DICT &&
        raw_op != LOAD_ATTR_METHOD_LAZY_DICT) {
        return {};
    }
    const auto* mc = reinterpret_cast<const _PyLoadMethodCache*>(cache_ptr);
    uint32_t ver = 0;
    std::memcpy(&ver, mc->type_version, 4u);
    PyObject* descr = nullptr;
    std::memcpy(&descr, mc->descr, sizeof(PyObject*));
    if (ver == 0u || !descr || !PyFunction_Check(descr)) return {};
    return CoreIcMethHint{true, ver, reinterpret_cast<PyFunctionObject*>(descr)};
}

CorePicAttrLayout resolve_pic_attr_layout(PyTypeObject* tp, PyObject* name) noexcept {
    if (!tp || !name || !PyUnicode_Check(name)) return {};
    if (tp->tp_getattro != PyObject_GenericGetAttr) return {};
    PyObject* descr = _PyType_LookupRef(tp, name);
    if (descr) {
        CorePicAttrLayout out{};
        if (Py_TYPE(descr) == &PyMemberDescr_Type) {
            auto* md = reinterpret_cast<PyMemberDescrObject*>(descr);
            if (md->d_common.d_type == tp && md->d_member->type == Py_T_OBJECT_EX) {
                const bool writable = (tp->tp_setattro == PyObject_GenericSetAttr) &&
                                      ((md->d_member->flags & Py_READONLY) == 0);
                out = CorePicAttrLayout{
                    true, true, writable, 0u, static_cast<int32_t>(md->d_member->offset)};
            }
        }
        Py_DECREF(descr);
        return out;
    }
    if (PyDictKeysObject* dk = unicode_inline_keys(tp)) {
        if (const int32_t idx = find_inline_key(dk, name, 255); idx >= 0) {
            const int32_t off = static_cast<int32_t>(
                tp->tp_basicsize + abi::PYDICTV_VALUES_OFF +
                static_cast<Py_ssize_t>(idx) * static_cast<Py_ssize_t>(sizeof(PyObject*)));
            return {true, false, tp->tp_setattro == PyObject_GenericSetAttr,
                    static_cast<uint16_t>(idx), off};
        }
    }
    return {};
}

int extract_inline_keys(PyTypeObject* tp, PyObject** out_names, int max_names) noexcept {
    PyDictKeysObject* dk = (out_names && max_names > 0) ? unicode_inline_keys(tp) : nullptr;
    if (!dk || dk->dk_nentries < 1 || dk->dk_nentries > max_names) return 0;
    PyDictUnicodeEntry* e = DK_UNICODE_ENTRIES(dk);
    for (Py_ssize_t i = 0; i < dk->dk_nentries; ++i) {
        if (!e[i].me_key) return 0;
        out_names[i] = e[i].me_key;
    }
    return static_cast<int>(dk->dk_nentries);
}

bool init_inline_values(
    PyObject* obj, PyTypeObject* tp, PyObject* const* names, PyObject* const* fields, int64_t k) noexcept {
#if !defined(Py_GIL_DISABLED)
    if (!obj || !tp || !names || !fields || k < 0) return false;
    if (!((tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) &&
          (tp->tp_flags & Py_TPFLAGS_HEAPTYPE) &&
          tp->tp_setattro == PyObject_GenericSetAttr &&
          _PyObject_GetManagedDict(obj) == nullptr)) {
        return false;
    }
    PyDictValues* dv = _PyObject_InlineValues(obj);
    PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
    if (!dv || !dv->valid || !dk || !DK_IS_UNICODE(dk) ||
        k > static_cast<int64_t>(dv->capacity) || k > static_cast<int64_t>(dk->dk_nentries)) {
        return false;
    }
    PyDictUnicodeEntry* entries = DK_UNICODE_ENTRIES(dk);
    for (int64_t i = 0; i < k; ++i) {
        PyObject* ek = entries[i].me_key;
        PyObject* nk = names[i];
        if (!ek || !nk ||
            (ek != nk && (!PyUnicode_CheckExact(ek) || !PyUnicode_CheckExact(nk) || PyUnicode_Compare(ek, nk) != 0))) {
            return false;
        }
    }
    for (int64_t i = 0; i < k; ++i) {
        PyObject* v = Py_NewRef(fields[i]);
        PyObject* old = dv->values[i];
        dv->values[i] = v;
        if (old) {
            Py_DECREF(old);
        } else {
            _PyDictValues_AddToInsertionOrder(dv, static_cast<Py_ssize_t>(i));
        }
    }
    return true;
#else
    (void)obj;
    (void)tp;
    (void)names;
    (void)fields;
    (void)k;
    return false;
#endif
}

CoreInlineShadowGuard inspect_inline_shadow_guard(
    [[maybe_unused]] PyTypeObject* tp, [[maybe_unused]] PyObject* name) noexcept {
#if !defined(Py_GIL_DISABLED)
    if (!tp || !name || !PyUnicode_Check(name) || !(tp->tp_flags & Py_TPFLAGS_MANAGED_DICT)) {
        return {};
    }
    PyDictKeysObject* dk = unicode_inline_keys(tp);
    if (!dk || dk->dk_nentries < 0 || dk->dk_nentries > 255) return {};
    return {true, static_cast<const void*>(dk), find_inline_key(dk, name, dk->dk_nentries),
            static_cast<int32_t>(offsetof(PyDictKeysObject, dk_nentries)),
            static_cast<int32_t>(offsetof(PyDictKeysObject, dk_version)),
            dk->dk_version, static_cast<int64_t>(dk->dk_nentries)};
#else
    return {};
#endif
}

bool instance_has_no_shadowing_attr(PyObject* self, PyTypeObject* tp, PyObject* name) noexcept {
    if (!self || !tp || !name || tp->tp_getattro != PyObject_GenericGetAttr) return false;
    if (tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) {
        PyDictObject* dict = nullptr;
        bool inline_ok = true;
        Py_BEGIN_CRITICAL_SECTION(self);
        dict = _PyObject_GetManagedDict(self);
        if (dict) {
            Py_INCREF(dict);
        } else if (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) {
            PyDictValues* dv = _PyObject_InlineValues(self);
            if (!dv || !dv->valid) {
                inline_ok = false;
            } else if (dv->size != 0) {
                PyDictKeysObject* dk = unicode_inline_keys(tp);
                if (!dk || dk->dk_nentries > dv->capacity) {
                    inline_ok = false;
                } else if (const int32_t i = find_inline_key(dk, name, dk->dk_nentries);
                           i >= 0 && dv->values[i] != nullptr) {
                    inline_ok = false;
                }
            }
        }
        Py_END_CRITICAL_SECTION();
        return dict ? dict_lacks_attr_consume(reinterpret_cast<PyObject*>(dict), name) : inline_ok;
    }
    if (tp->tp_dictoffset != 0) {
        PyObject* dict = nullptr;
        Py_BEGIN_CRITICAL_SECTION(self);
        PyObject** dictptr = _PyObject_GetDictPtr(self);
        if (dictptr && *dictptr) dict = Py_NewRef(*dictptr);
        Py_END_CRITICAL_SECTION();
        return dict_lacks_attr_consume(dict, name);
    }
    return true;
}

bool store_inline_value_obj(
    PyObject* obj, PyTypeObject* tp, int32_t byte_off, uint16_t slot_idx, PyObject* val) noexcept {
    PyDictValues* dv = valid_unmaterialized_dv(obj, tp);
    if (!dv) return false;
    assign_inline_slot(
        dv, reinterpret_cast<PyObject**>(reinterpret_cast<char*>(obj) + byte_off),
        static_cast<Py_ssize_t>(slot_idx), Py_NewRef(val));
    return true;
}

int64_t store_inline_value_f64(
    PyObject* obj, PyTypeObject* tp, int32_t byte_off, uint16_t slot_idx, double val) noexcept {
    PyDictValues* dv = valid_unmaterialized_dv(obj, tp);
    if (!dv) return -1;
    auto* sp = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(obj) + byte_off);
    if (*sp && PyFloat_CheckExact(*sp) && Py_REFCNT(*sp) == 1) {
        reinterpret_cast<PyFloatObject*>(*sp)->ob_fval = val;
        return 1;
    }
    PyObject* nf = PyFloat_FromDouble(val);
    if (!nf) return 0;
    assign_inline_slot(dv, sp, static_cast<Py_ssize_t>(slot_idx), nf);
    return 1;
}

PyObject* lookup_type_attr_ref(PyTypeObject* tp, PyObject* name) noexcept {
    if (!tp || !name) return nullptr;
    return _PyType_LookupRef(tp, name);
}

PyDictObject* get_managed_dict(PyObject* self) noexcept {
    if (!self || !(Py_TYPE(self)->tp_flags & Py_TPFLAGS_MANAGED_DICT)) return nullptr;
    return _PyObject_GetManagedDict(self);
}

void publish_managed_dict(PyObject* self, PyDictObject* dict) noexcept {
    if (!self || !(Py_TYPE(self)->tp_flags & Py_TPFLAGS_MANAGED_DICT)) return;
    PyManagedDictPointer* mp = _PyObject_ManagedDictPointer(self);
    std::atomic_ref<PyDictObject*>(mp->dict).store(dict, std::memory_order_release);
}

PyDictObject* take_managed_dict(PyObject* self) noexcept {
    if (!self || !(Py_TYPE(self)->tp_flags & Py_TPFLAGS_MANAGED_DICT)) return nullptr;
    PyManagedDictPointer* mp = _PyObject_ManagedDictPointer(self);
    return std::atomic_ref<PyDictObject*>(mp->dict).exchange(nullptr, std::memory_order_acq_rel);
}

bool has_managed_weakrefs(PyObject* self) noexcept {
    if (!self || !(Py_TYPE(self)->tp_flags & Py_TPFLAGS_MANAGED_WEAKREF)) return false;
    auto* wr_ptr = reinterpret_cast<PyObject* const*>(
        reinterpret_cast<const char*>(self) + MANAGED_WEAKREF_OFFSET);
    return *wr_ptr != nullptr;
}

bool can_init_swar_inline_315t(PyTypeObject* tp, uint8_t num_slots) noexcept {
    if (num_slots < 1u || num_slots > abi::SWAR_MAX_SLOTS || !unicode_inline_keys(tp)) {
        return false;
    }
    return _PyInlineValuesSize(tp) >= 16u + static_cast<size_t>(num_slots) * sizeof(uint64_t);
}

bool has_default_swar_descriptors(PyTypeObject* tp) noexcept {
    if (!tp || !tp->tp_dict || !PyDict_Check(tp->tp_dict)) return false;

    // 1. Verify `tp->tp_dict["__dict__"]` is CPython's own getset descriptor for `tp`.
    PyObject* dict_descr = nullptr;
    const int drc = PyDict_GetItemStringRef(tp->tp_dict, "__dict__", &dict_descr);
    if (drc <= 0 || !dict_descr) {
        if (drc < 0) PyErr_Clear();
        return false;
    }
    auto* gsd = reinterpret_cast<PyGetSetDescrObject*>(dict_descr);
    const bool dict_descr_ok =
        (Py_TYPE(dict_descr) == &PyGetSetDescr_Type) &&
        (gsd->d_getset != nullptr) &&
        (gsd->d_getset->name != nullptr) &&
        (std::strcmp(gsd->d_getset->name, "__dict__") == 0) &&
        (gsd->d_common.d_type == nullptr || gsd->d_common.d_type == &PyBaseObject_Type ||
         gsd->d_common.d_type == tp);
    Py_DECREF(dict_descr);
    if (!dict_descr_ok) return false;

    // 2. Verify MRO did not override `__getstate__`, `__reduce__`, or `__reduce_ex__`.
    static constexpr const char* SPECIALS[3] = {"__getstate__", "__reduce__", "__reduce_ex__"};
    for (const char* sname : SPECIALS) {
        PyObject* key = PyUnicode_InternFromString(sname);
        if (!key) {
            PyErr_Clear();
            return false;
        }
        PyObject* base_d = _PyType_LookupRef(&PyBaseObject_Type, key);
        PyObject* tp_d = _PyType_LookupRef(tp, key);
        Py_DECREF(key);
        const bool same = (base_d == tp_d);
        Py_XDECREF(base_d);
        Py_XDECREF(tp_d);
        if (!same) return false;
    }
    return true;
}

} // namespace v16::core
#endif // !defined(V16_PURE_PUBLIC_FALLBACK)

namespace v16::py::island {
namespace {

/// Resolve CPython 3.15 LOAD_COMMON_CONSTANT entries via public C-API handles.
PyObject* load_common_constant_public(uint32_t idx) noexcept {
    switch (idx) {
        case 0u: return Py_NewRef(PyExc_AssertionError);
        case 1u: return Py_NewRef(PyExc_NotImplementedError);
        case 2u: return Py_NewRef(reinterpret_cast<PyObject*>(&PyTuple_Type));
        case 3u:
        case 4u: {
            PyObject* builtins = PyEval_GetBuiltins();
            if (builtins == nullptr) {
                PyErr_SetString(PyExc_SystemError, "missing builtins dict");
                return nullptr;
            }
            PyObject* fn = PyDict_GetItemString(builtins, idx == 3u ? "all" : "any");
            if (fn == nullptr) {
                PyErr_SetString(PyExc_SystemError, "missing common builtin");
                return nullptr;
            }
            return Py_NewRef(fn);
        }
        case 5u: return Py_NewRef(reinterpret_cast<PyObject*>(&PyList_Type));
        case 6u: return Py_NewRef(reinterpret_cast<PyObject*>(&PySet_Type));
        case 7u: return Py_NewRef(Py_None);
        case 8u: return PyUnicode_FromStringAndSize("", 0);
        case 9u: return Py_NewRef(Py_True);
        case 10u: return Py_NewRef(Py_False);
        case 11u: return PyLong_FromLong(-1);
        default:
            PyErr_SetString(PyExc_SystemError, "LOAD_COMMON_CONSTANT index out of range");
            return nullptr;
    }
}

} // namespace

#if !defined(V16_PURE_PUBLIC_FALLBACK)

bool is_active() noexcept { return true; }

bool is_gil_enabled_runtime() noexcept {
#ifdef Py_GIL_DISABLED
    return _PyEval_IsGILEnabled(PyThreadState_GET()) != 0;
#else
    return true;
#endif
}

uint8_t deinstrument_opcode(uint8_t op) noexcept { return _PyCode_Deinstrument(op); }

uint8_t base_opcode(uint8_t op) noexcept {
    const uint8_t raw = _PyCode_Deinstrument(op);
    const uint8_t d   = _PyOpcode_Deopt[raw];
    return d != 0u ? d : raw;
}

uint8_t inline_cache_units(uint8_t raw_op) noexcept {
    return _PyOpcode_Caches[_PyCode_Deinstrument(raw_op)];
}

const uint16_t* direct_code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept {
    if (co == nullptr) {
        out_len = 0;
        return nullptr;
    }
    out_len = Py_SIZE(co);
    return reinterpret_cast<const uint16_t*>(_PyCode_CODE(co));
}

PyObject* load_common_constant(uint32_t idx) noexcept {
    if (idx < NUM_COMMON_CONSTANTS) {
        PyInterpreterState* interp = PyInterpreterState_Get();
        if (interp != nullptr && interp->common_consts[idx] != nullptr)
            return Py_NewRef(interp->common_consts[idx]);
    }
    return load_common_constant_public(idx);
}

const uintptr_t* eval_breaker_address(PyThreadState* ts, uintptr_t& out_clean) noexcept {
    if (ts == nullptr) {
        out_clean = 0u;
        return nullptr;
    }
    const uintptr_t cur = _Py_atomic_load_uintptr_relaxed(&ts->eval_breaker);
    out_clean           = cur & ~static_cast<uintptr_t>(_PY_EVAL_EVENTS_MASK);
    return &ts->eval_breaker;
}

int handle_pending_eval(PyThreadState* ts) noexcept {
    return (ts != nullptr) ? _Py_HandlePending(ts) : PyErr_CheckSignals();
}

bool has_active_observation(PyThreadState* ts, PyCodeObject* co) noexcept {
    if (ts != nullptr && (ts->c_tracefunc != nullptr || ts->c_profilefunc != nullptr))
        return true;
    if (ts != nullptr && ts->interp != nullptr) {
        const auto& gm = ts->interp->monitors;
        for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
            if (gm.tools[i] != 0u) return true;
    }
    if (co != nullptr && co->_co_monitoring != nullptr) {
        const auto& am = co->_co_monitoring->active_monitors;
        for (size_t i = 0; i < _PY_MONITORING_UNGROUPED_EVENTS; ++i)
            if (am.tools[i] != 0u) return true;
    }
    return false;
}

PyObject* load_inline_dict_value(PyObject* obj, PyTypeObject* tp, uint16_t slot_idx) noexcept {
    if (obj == nullptr || tp == nullptr || !(tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) ||
        _PyObject_GetManagedDict(obj) != nullptr) {
        return nullptr;
    }
#if defined(Py_GIL_DISABLED)
    PyDictValues* dv = _PyObject_InlineValues(obj);
    if (dv == nullptr || !_Py_atomic_load_uint8_relaxed(&dv->valid) || slot_idx >= dv->capacity)
        return nullptr;
    PyObject** slot = &dv->values[slot_idx];
    auto*      cand = static_cast<PyObject*>(_Py_atomic_load_ptr_relaxed(slot));
    if (cand != nullptr && _Py_TryIncrefCompare(slot, cand)) return cand;
    PyObject* locked_res = nullptr;
    Py_BEGIN_CRITICAL_SECTION(obj);
    if (_PyObject_GetManagedDict(obj) == nullptr && dv->valid && slot_idx < dv->capacity &&
        dv->values[slot_idx] != nullptr) {
        locked_res = Py_NewRef(dv->values[slot_idx]);
    }
    Py_END_CRITICAL_SECTION();
    return locked_res;
#else
    PyDictValues* dv = _PyObject_InlineValues(obj);
    if (dv == nullptr || !dv->valid || slot_idx >= dv->capacity || dv->values[slot_idx] == nullptr)
        return nullptr;
    return Py_NewRef(dv->values[slot_idx]);
#endif
}

bool attach_frame_traceback(PyFunctionObject* func, int lasti_bytes,
                            PyObject* const* locals_arr, size_t n_locals) noexcept {
    if (func == nullptr || !PyFunction_Check(func)) return false;
    PyThreadState* ts = PyThreadState_GetUnchecked();
    PyObject* active_exc = PyErr_GetRaisedException();
    if (ts == nullptr || active_exc == nullptr) {
        if (active_exc != nullptr) PyErr_SetRaisedException(active_exc);
        return false;
    }
    auto* co      = reinterpret_cast<PyCodeObject*>(func->func_code);
    auto* globals = func->func_globals;
    PyFrameObject* frame = PyFrame_New(ts, co, globals, nullptr);
    if (frame == nullptr) {
        PyErr_Clear();
        PyErr_SetRaisedException(active_exc);
        return false;
    }
    _PyInterpreterFrame* iframe = frame->f_frame;
    const auto nplus            = static_cast<size_t>(co->co_nlocalsplus);
    const auto* kinds = (co->co_localspluskinds != nullptr && PyBytes_Check(co->co_localspluskinds))
        ? reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(co->co_localspluskinds))
        : nullptr;
    const int free_base = co->co_nlocalsplus - co->co_nfreevars;
    for (size_t i = 0; i < nplus; ++i) {
        const uint8_t kind = (kinds != nullptr) ? kinds[i] : uint8_t{CO_FAST_LOCAL};
        PyObject* val = (locals_arr != nullptr && i < n_locals) ? locals_arr[i] : nullptr;
        if (val == nullptr && (kind & CO_FAST_FREE) != 0u && func->func_closure != nullptr &&
            PyTuple_Check(func->func_closure)) {
            const int fidx = static_cast<int>(i) - free_base;
            if (fidx >= 0 && fidx < PyTuple_GET_SIZE(func->func_closure))
                val = PyTuple_GET_ITEM(func->func_closure, fidx);
        }
        if (val == nullptr) continue;
        if ((kind & (CO_FAST_CELL | CO_FAST_FREE)) != 0u && !PyCell_Check(val)) {
            PyObject* cell = PyCell_New(val);
            if (cell != nullptr) {
                if (!PyStackRef_IsNull(iframe->localsplus[i]))
                    PyStackRef_CLOSE(iframe->localsplus[i]);
                iframe->localsplus[i] = PyStackRef_FromPyObjectNew(cell);
                Py_DECREF(cell);
            } else {
                PyErr_Clear();
            }
        } else {
            if (!PyStackRef_IsNull(iframe->localsplus[i]))
                PyStackRef_CLOSE(iframe->localsplus[i]);
            iframe->localsplus[i] = PyStackRef_FromPyObjectNew(val);
        }
    }
    const Py_ssize_t code_len = Py_SIZE(co);
    Py_ssize_t u_idx = (lasti_bytes >= 0)
        ? static_cast<Py_ssize_t>(lasti_bytes) / static_cast<Py_ssize_t>(sizeof(_Py_CODEUNIT))
        : 0;
    if (u_idx >= code_len) u_idx = (code_len > 0) ? (code_len - 1) : 0;
    iframe->instr_ptr = _PyCode_CODE(co) + u_idx;

    PyErr_SetRaisedException(active_exc);
    const int tb_rc = PyTraceBack_Here(frame);
    Py_DECREF(frame);
    return tb_rc == 0;
}

#else // V16_PURE_PUBLIC_FALLBACK

bool is_active() noexcept { return false; }

bool is_gil_enabled_runtime() noexcept {
#ifdef Py_GIL_DISABLED
    PyObject* gil_enabled = PySys_GetObject("_is_gil_enabled");
    if (gil_enabled == nullptr) return true;
    PyObject* result = PyObject_CallNoArgs(gil_enabled);
    if (result == nullptr) {
        PyErr_Clear();
        return true;
    }
    const int enabled = PyObject_IsTrue(result);
    Py_DECREF(result);
    if (enabled < 0) {
        PyErr_Clear();
        return true;
    }
    return enabled != 0;
#else
    return true;
#endif
}

uint8_t deinstrument_opcode(uint8_t op) noexcept { return op; }

uint8_t base_opcode(uint8_t op) noexcept { return op; }

uint8_t inline_cache_units(uint8_t) noexcept { return 0u; }

const uint16_t* direct_code_units(PyCodeObject*, Py_ssize_t& out_len) noexcept {
    out_len = 0;
    return nullptr;
}

PyObject* load_common_constant(uint32_t idx) noexcept {
    return load_common_constant_public(idx);
}

const uintptr_t* eval_breaker_address(PyThreadState*, uintptr_t& out_clean) noexcept {
    out_clean = 0u;
    return nullptr;
}

int handle_pending_eval(PyThreadState*) noexcept { return PyErr_CheckSignals(); }

bool has_active_observation(PyThreadState* ts, PyCodeObject*) noexcept {
    return ts != nullptr && (ts->c_tracefunc != nullptr || ts->c_profilefunc != nullptr);
}

PyObject* load_inline_dict_value(PyObject*, PyTypeObject*, uint16_t) noexcept {
    return nullptr;
}

bool attach_frame_traceback(PyFunctionObject* func, int,
                            PyObject* const* locals_arr, size_t n_locals) noexcept {
    if (func == nullptr || !PyFunction_Check(func)) return false;
    PyThreadState* ts = PyThreadState_GetUnchecked();
    PyObject* active_exc = PyErr_GetRaisedException();
    if (ts == nullptr || active_exc == nullptr) {
        if (active_exc != nullptr) PyErr_SetRaisedException(active_exc);
        return false;
    }
    PyObject* raw_co = PyFunction_GetCode(reinterpret_cast<PyObject*>(func));
    auto*     co     = reinterpret_cast<PyCodeObject*>(raw_co);
    PyObject* globals = PyFunction_GetGlobals(reinterpret_cast<PyObject*>(func));
    PyFrameObject* frame = PyFrame_New(ts, co, globals, nullptr);
    if (frame == nullptr) {
        PyErr_Clear();
        PyErr_SetRaisedException(active_exc);
        return false;
    }
    PyObject* floc = PyObject_GetAttrString(reinterpret_cast<PyObject*>(frame), "f_locals");
    PyObject* varnames = PyObject_GetAttrString(reinterpret_cast<PyObject*>(co), "co_varnames");
    if (floc != nullptr && varnames != nullptr && PyTuple_Check(varnames) &&
        locals_arr != nullptr) {
        const auto vn_cnt = static_cast<size_t>(PyTuple_GET_SIZE(varnames));
        const size_t lim  = n_locals < vn_cnt ? n_locals : vn_cnt;
        for (size_t i = 0; i < lim; ++i) {
            if (locals_arr[i] == nullptr) continue;
            PyObject* val = PyCell_Check(locals_arr[i])
                ? PyCell_GET(locals_arr[i]) : locals_arr[i];
            if (val != nullptr && PyObject_SetItem(floc, PyTuple_GET_ITEM(varnames, i), val) < 0)
                PyErr_Clear();
        }
    } else {
        PyErr_Clear();
    }
    Py_XDECREF(varnames);
    Py_XDECREF(floc);
    PyErr_SetRaisedException(active_exc);
    const int tb_rc = PyTraceBack_Here(frame);
    Py_DECREF(frame);
    return tb_rc == 0;
}

#endif // !defined(V16_PURE_PUBLIC_FALLBACK)

} // namespace v16::py::island

