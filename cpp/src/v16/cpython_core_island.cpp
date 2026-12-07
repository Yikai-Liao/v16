// SPDX-License-Identifier: MIT
// SOLE `Py_BUILD_CORE` translation unit in V16.
// All `<internal/pycore_*.h>` dependencies and ABI `static_assert`s are quarantined here.
#define PY_SSIZE_T_CLEAN
#define Py_BUILD_CORE // SOLE_CORE_ISLAND

#include "cpython_core_island.hpp"

#include <atomic>
#include <cstring>

#include <Python.h>
#include <opcode_ids.h>
#include <structmember.h>
#include <internal/pycore_code.h>
#include <internal/pycore_dict.h>
#include <internal/pycore_function.h>
#include <internal/pycore_long.h>
#include <internal/pycore_object.h>
#define NEED_OPCODE_METADATA
#include <internal/pycore_opcode_metadata.h>

#include "v16/abi_layout.hpp"

namespace v16::core {

static_assert(sizeof(_Py_CODEUNIT) == sizeof(CoreCodeUnit), "_Py_CODEUNIT size drift");
static_assert(offsetof(_Py_CODEUNIT, op.code) == offsetof(CoreCodeUnit, code), "_Py_CODEUNIT::code drift");
static_assert(offsetof(_Py_CODEUNIT, op.arg) == offsetof(CoreCodeUnit, arg), "_Py_CODEUNIT::arg drift");
static_assert(sizeof(PyCodeAddressRange) <= sizeof(CoreLineCursor::opaque),
              "CoreLineCursor opaque storage too small for PyCodeAddressRange");
static_assert(alignof(PyCodeAddressRange) <= alignof(CoreLineCursor),
              "CoreLineCursor alignment insufficient for PyCodeAddressRange");
static_assert(abi::SWAR_MAX_SLOTS == SHARED_KEYS_MAX_SIZE,
              "SWAR_MAX_SLOTS must strictly match CPython SHARED_KEYS_MAX_SIZE (30)");
static_assert(offsetof(abi::SwarHeader, num_slots) == offsetof(PyDictValues, capacity),
              "SwarHeader::num_slots must reuse PyDictValues::capacity (+0) when dv_valid == 0");
static_assert(offsetof(abi::SwarHeader, swar_flags) == offsetof(PyDictValues, size),
              "SwarHeader::swar_flags must reuse PyDictValues::size (+1) when dv_valid == 0");
static_assert(offsetof(abi::SwarHeader, dv_embedded) == offsetof(PyDictValues, embedded),
              "SwarHeader::dv_embedded must reuse PyDictValues::embedded (+2) when dv_valid == 0");
static_assert(offsetof(abi::SwarHeader, dv_valid) == offsetof(PyDictValues, valid),
              "SwarHeader::dv_valid must alias PyDictValues::valid (+3)");
static_assert(offsetof(PyDictValues, values) == sizeof(abi::SwarHeader),
              "PyDictValues::values must begin immediately after 8B SwarHeader");
#if defined(Py_GIL_DISABLED)
static_assert(sizeof(PyMutex) == 1u, "CPython 3.15t PyMutex must be 1 byte");
static_assert(offsetof(PyMutex, _bits) == 0u, "CPython 3.15t PyMutex::_bits must be at +0");
static_assert(offsetof(PyObject, ob_mutex) == abi::PYOBJECT_MUTEX_OFF,
              "CPython 3.15t PyObject::ob_mutex offset drift");
#endif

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
    if ((tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
        PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
        if (dk && DK_IS_UNICODE(dk)) {
            PyDictUnicodeEntry* e = DK_UNICODE_ENTRIES(dk);
            for (Py_ssize_t i = 0; i < dk->dk_nentries && i < 255; ++i) {
                if (e[i].me_key && PyUnicode_Compare(e[i].me_key, name) == 0) {
                    const bool writable = (tp->tp_setattro == PyObject_GenericSetAttr);
                    const int32_t off = static_cast<int32_t>(
                        tp->tp_basicsize + abi::PYDICTV_VALUES_OFF +
                        static_cast<Py_ssize_t>(i) * static_cast<Py_ssize_t>(sizeof(PyObject*)));
                    return CorePicAttrLayout{true, false, writable, static_cast<uint16_t>(i), off};
                }
            }
        }
    }
    return {};
}

int extract_inline_keys(PyTypeObject* tp, PyObject** out_names, int max_names) noexcept {
    if (!tp || !out_names || max_names <= 0) return 0;
    if (!(tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
        return 0;
    }
    PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
    if (!dk || !DK_IS_UNICODE(dk) || dk->dk_nentries < 1 || dk->dk_nentries > max_names) {
        return 0;
    }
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
        k > static_cast<int64_t>(dv->capacity) || k > static_cast<int64_t>(dk->dk_nentries) || k > 32) {
        return false;
    }
    PyDictUnicodeEntry* entries = DK_UNICODE_ENTRIES(dk);
    int32_t slot_map[32]{};
    uint32_t used_mask = 0u;
    for (int64_t i = 0; i < k; ++i) {
        PyObject* nk = names[i];
        if (!nk) return false;
        int32_t found = -1;
        for (Py_ssize_t j = 0; j < dk->dk_nentries; ++j) {
            PyObject* ek = entries[j].me_key;
            if (ek && (ek == nk || (PyUnicode_CheckExact(ek) && PyUnicode_CheckExact(nk) && PyUnicode_Compare(ek, nk) == 0))) {
                found = static_cast<int32_t>(j);
                break;
            }
        }
        if (found < 0 || found >= 32 || found >= static_cast<int32_t>(dv->capacity) ||
            (used_mask & (1u << static_cast<unsigned>(found))) != 0u) return false;
        used_mask |= (1u << static_cast<unsigned>(found));
        slot_map[i] = found;
    }
    for (int64_t i = 0; i < k; ++i) {
        const int32_t sidx = slot_map[i];
        PyObject* v = Py_NewRef(fields[i]);
        PyObject* old = dv->values[sidx];
        dv->values[sidx] = v;
        if (old) {
            Py_DECREF(old);
        } else {
            _PyDictValues_AddToInsertionOrder(dv, static_cast<Py_ssize_t>(sidx));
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

CoreInlineShadowGuard inspect_inline_shadow_guard(PyTypeObject* tp, PyObject* name) noexcept {
#if !defined(Py_GIL_DISABLED)
    if (!tp || !name || !PyUnicode_Check(name)) return {};
    if (!((tp->tp_flags & Py_TPFLAGS_MANAGED_DICT) &&
          (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) &&
          (tp->tp_flags & Py_TPFLAGS_HEAPTYPE))) {
        return {};
    }
    PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
    if (!dk || !DK_IS_UNICODE(dk) || dk->dk_nentries < 0 || dk->dk_nentries > 255) {
        return {};
    }
    int32_t match_idx = -1;
    PyDictUnicodeEntry* entries = DK_UNICODE_ENTRIES(dk);
    for (Py_ssize_t i = 0; i < dk->dk_nentries; ++i) {
        PyObject* k = entries[i].me_key;
        if (k && (k == name || (PyUnicode_CheckExact(k) && PyUnicode_Compare(k, name) == 0))) {
            match_idx = static_cast<int32_t>(i);
            break;
        }
    }
    return CoreInlineShadowGuard{
        true,
        static_cast<const void*>(dk),
        match_idx,
        static_cast<int32_t>(offsetof(PyDictKeysObject, dk_nentries)),
        static_cast<int32_t>(offsetof(PyDictKeysObject, dk_version)),
        dk->dk_version,
        static_cast<int64_t>(dk->dk_nentries),
    };
#else
    (void)tp;
    (void)name;
    return {};
#endif
}

bool instance_has_no_shadowing_attr(PyObject* self, PyTypeObject* tp, PyObject* name) noexcept {
    if (!self || !tp || !name) return false;
    if (tp->tp_getattro != PyObject_GenericGetAttr) return false;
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
                if (!(tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                    inline_ok = false;
                } else {
                    PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
                    if (!dk || !DK_IS_UNICODE(dk) || dk->dk_nentries > dv->capacity) {
                        inline_ok = false;
                    } else {
                        PyDictUnicodeEntry* entries = DK_UNICODE_ENTRIES(dk);
                        for (Py_ssize_t i = 0; i < dk->dk_nentries; ++i) {
                            PyObject* k = entries[i].me_key;
                            if (!k) continue;
                            if (k == name || (PyUnicode_CheckExact(k) && PyUnicode_Compare(k, name) == 0)) {
                                if (dv->values[i] != nullptr) inline_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
        }
        Py_END_CRITICAL_SECTION();
        if (!dict) return inline_ok;
        PyObject* val = nullptr;
        const int rc = PyDict_GetItemRef(reinterpret_cast<PyObject*>(dict), name, &val);
        Py_DECREF(dict);
        if (rc != 0) {
            Py_XDECREF(val);
            PyErr_Clear();
            return false;
        }
        return true;
    }
    if (tp->tp_dictoffset != 0) {
        PyObject* dict = nullptr;
        Py_BEGIN_CRITICAL_SECTION(self);
        PyObject** dictptr = _PyObject_GetDictPtr(self);
        if (dictptr && *dictptr) dict = Py_NewRef(*dictptr);
        Py_END_CRITICAL_SECTION();
        if (dict) {
            PyObject* val = nullptr;
            const int rc = PyDict_GetItemRef(dict, name, &val);
            Py_DECREF(dict);
            if (rc != 0) {
                Py_XDECREF(val);
                PyErr_Clear();
                return false;
            }
        }
    }
    return true;
}

bool store_inline_value_obj(
    PyObject* obj, PyTypeObject* tp, int32_t byte_off, uint16_t slot_idx, PyObject* val) noexcept {
    if (!obj || !tp || _PyObject_GetManagedDict(obj) != nullptr) return false;
    char* base = reinterpret_cast<char*>(obj);
    auto* dv = reinterpret_cast<PyDictValues*>(base + tp->tp_basicsize);
    if (!dv->valid) return false;
    auto* sp = reinterpret_cast<PyObject**>(base + byte_off);
    PyObject* old = *sp;
    Py_INCREF(val);
    *sp = val;
    if (old) {
        Py_DECREF(old);
    } else {
        _PyDictValues_AddToInsertionOrder(dv, static_cast<Py_ssize_t>(slot_idx));
    }
    return true;
}

int64_t store_inline_value_f64(
    PyObject* obj, PyTypeObject* tp, int32_t byte_off, uint16_t slot_idx, double val) noexcept {
    if (!obj || !tp || _PyObject_GetManagedDict(obj) != nullptr) return -1;
    char* base = reinterpret_cast<char*>(obj);
    auto* dv = reinterpret_cast<PyDictValues*>(base + tp->tp_basicsize);
    if (!dv->valid) return -1;
    auto* sp = reinterpret_cast<PyObject**>(base + byte_off);
    PyObject* old = *sp;
    if (old && PyFloat_CheckExact(old) && Py_REFCNT(old) == 1) {
        reinterpret_cast<PyFloatObject*>(old)->ob_fval = val;
        return 1;
    }
    PyObject* nf = PyFloat_FromDouble(val);
    if (!nf) return 0;
    *sp = nf;
    if (old) {
        Py_DECREF(old);
    } else {
        _PyDictValues_AddToInsertionOrder(dv, static_cast<Py_ssize_t>(slot_idx));
    }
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
    if (!tp || num_slots < 1u || num_slots > abi::SWAR_MAX_SLOTS) return false;
    if ((PyType_GetFlags(tp) & Py_TPFLAGS_INLINE_VALUES) == 0u) return false;
    if ((tp->tp_flags & Py_TPFLAGS_HEAPTYPE) == 0u) return false;
    PyDictKeysObject* keys = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
    if (!keys) return false;
    const size_t avail = _PyInlineValuesSize(tp);
    const size_t needed = 16u + static_cast<size_t>(num_slots) * sizeof(uint64_t);
    return avail >= needed;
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
