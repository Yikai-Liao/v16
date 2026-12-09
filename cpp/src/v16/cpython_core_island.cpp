// SPDX-License-Identifier: MIT
// SOLE `Py_BUILD_CORE` translation unit in V16.
// All `<internal/pycore_*.h>` dependencies and ABI `static_assert`s are quarantined here.
#define PY_SSIZE_T_CLEAN
#define Py_BUILD_CORE // SOLE_CORE_ISLAND

#include "cpython_core_island.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include <Python.h>
#include <internal/pycore_code.h>
#include <internal/pycore_dict.h>
#include <internal/pycore_function.h>
#include <internal/pycore_object.h>
#define NEED_OPCODE_METADATA
#include <internal/pycore_opcode_metadata.h>
#include <opcode_ids.h>
#include <structmember.h>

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
[[nodiscard]] inline bool has_managed_dict_slot(PyObject* self) noexcept {
    return self && (Py_TYPE(self)->tp_flags & Py_TPFLAGS_MANAGED_DICT) != 0;
}
inline void sync_line_cursor(
    CoreLineCursor& cur, const PyCodeAddressRange* lr, uint8_t ok) noexcept {
    cur.valid = ok;
    cur.ar_start = ok ? lr->ar_start : 0;
    cur.ar_end = ok ? lr->ar_end : 0;
    cur.ar_line = ok ? lr->ar_line : 0;
}
} // namespace

const CoreCodeUnit* code_units(PyCodeObject* co, Py_ssize_t& out_len) noexcept {
    out_len = co ? Py_SIZE(co) : 0;
    return co ? reinterpret_cast<const CoreCodeUnit*>(_PyCode_CODE(co)) : nullptr;
}

const uint8_t* opcode_deopt_table() noexcept { return _PyOpcode_Deopt; }

const uint8_t* opcode_caches_table() noexcept { return _PyOpcode_Caches; }

void line_cursor_init(PyCodeObject* co, CoreLineCursor& cur) noexcept {
    sync_line_cursor(cur, nullptr, 0u);
    if (!co) return;
    auto* lr = reinterpret_cast<PyCodeAddressRange*>(cur.opaque);
    std::memset(lr, 0, sizeof(PyCodeAddressRange));
    _PyCode_InitAddressRange(co, lr);
    if (_PyLineTable_NextAddressRange(lr) != 0) sync_line_cursor(cur, lr, 1u);
}

uint32_t line_cursor_advance(
    CoreLineCursor& cur, int32_t byte_off, int32_t fallback_line) noexcept {
    auto* lr = reinterpret_cast<PyCodeAddressRange*>(cur.opaque);
    while (cur.valid != 0u && cur.ar_end <= byte_off) {
        sync_line_cursor(cur, lr, _PyLineTable_NextAddressRange(lr) != 0 ? 1u : 0u);
    }
    const int32_t rln = (cur.valid != 0u && cur.ar_start <= byte_off && cur.ar_line > 0)
                            ? cur.ar_line
                            : fallback_line;
    return static_cast<uint32_t>(rln > 0 ? rln : 0);
}

CoreIcAttrHint read_ic_attr(uint8_t raw_op, const CoreCodeUnit* cache_ptr) noexcept {
    const bool is_slot = (raw_op == LOAD_ATTR_SLOT || raw_op == STORE_ATTR_SLOT);
    if (!cache_ptr || (!is_slot && raw_op != LOAD_ATTR_INSTANCE_VALUE &&
                       raw_op != STORE_ATTR_INSTANCE_VALUE)) {
        return {};
    }
    const auto* ac = reinterpret_cast<const _PyAttrCache*>(cache_ptr);
    uint32_t ver = 0;
    std::memcpy(&ver, ac->version, 4u);
    return ver ? CoreIcAttrHint{true, is_slot, ver, static_cast<int32_t>(ac->index)}
               : CoreIcAttrHint{};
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
    [[maybe_unused]] PyObject* obj, [[maybe_unused]] PyTypeObject* tp,
    [[maybe_unused]] PyObject* const* names, [[maybe_unused]] PyObject* const* fields,
    [[maybe_unused]] int64_t k) noexcept {
#if !defined(Py_GIL_DISABLED)
    if (!names || !fields || k < 0 || !tp || tp->tp_setattro != PyObject_GenericSetAttr) {
        return false;
    }
    PyDictKeysObject* dk = unicode_inline_keys(tp);
    PyDictValues* dv = dk ? valid_unmaterialized_dv(obj, tp) : nullptr;
    if (!dv || k > static_cast<int64_t>(dv->capacity) || k > dk->dk_nentries) return false;
    PyDictUnicodeEntry* entries = DK_UNICODE_ENTRIES(dk);
    for (int64_t i = 0; i < k; ++i) {
        if (!names[i] || !PyUnicode_CheckExact(names[i]) ||
            !unicode_key_matches(entries[i].me_key, names[i])) {
            return false;
        }
    }
    for (int64_t i = 0; i < k; ++i) {
        assign_inline_slot(
            dv, &dv->values[i], static_cast<Py_ssize_t>(i), Py_NewRef(fields[i]));
    }
    return true;
#else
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
    return has_managed_dict_slot(self) ? _PyObject_GetManagedDict(self) : nullptr;
}

void publish_managed_dict(PyObject* self, PyDictObject* dict) noexcept {
    if (!has_managed_dict_slot(self)) return;
    std::atomic_ref<PyDictObject*>(_PyObject_ManagedDictPointer(self)->dict)
        .store(dict, std::memory_order_release);
}

PyDictObject* take_managed_dict(PyObject* self) noexcept {
    if (!has_managed_dict_slot(self)) return nullptr;
    return std::atomic_ref<PyDictObject*>(_PyObject_ManagedDictPointer(self)->dict)
        .exchange(nullptr, std::memory_order_acq_rel);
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

namespace {
struct ArrayDescrCache {
    std::atomic<PyTypeObject*> tp{nullptr};
    std::atomic<const void*> descrs[12]{};
};

using substrate::SpanDType;
inline constexpr SpanDType LONG_I = sizeof(long) == 8u ? SpanDType::I64 : SpanDType::I32;
inline constexpr SpanDType LONG_U = sizeof(unsigned long) == 8u ? SpanDType::U64 : SpanDType::U32;
inline constexpr SpanDType ARRAY_DTYPES[12] = {
    SpanDType::I8,  SpanDType::U8,  SpanDType::I16, SpanDType::U16,
    SpanDType::I32, SpanDType::U32, LONG_I,         LONG_U,
    SpanDType::I64, SpanDType::U64, SpanDType::F32, SpanDType::F64};

[[nodiscard]] const ArrayDescrCache* ensure_array_cache() noexcept {
    static ArrayDescrCache s_cache{};
    if (s_cache.tp.load(std::memory_order_acquire) != nullptr) return &s_cache;
    if (!Py_IsInitialized() || PyErr_Occurred()) return nullptr;
    PyObject* mod = PyImport_ImportModule("array");
    PyObject* cls = mod ? PyObject_GetAttrString(mod, "array") : nullptr;
    Py_XDECREF(mod);
    if (!cls || !PyType_Check(cls)) { Py_XDECREF(cls); PyErr_Clear(); return nullptr; }
    static constexpr char ARRAY_CODES[12] = {
        'b', 'B', 'h', 'H', 'i', 'I', 'l', 'L', 'q', 'Q', 'f', 'd'};
    static constexpr char ZERO8[8] = {};
    const void* descrs[12]{};
    for (size_t i = 0; i < 12u; ++i) {
        const char code[2] = {ARRAY_CODES[i], '\0'};
        PyObject* inst = PyObject_CallFunction(cls, "sy#", code, ZERO8, Py_ssize_t{8});
        Py_buffer view{};
        if (inst && PyObject_GetBuffer(inst, &view, PyBUF_SIMPLE) == 0) {
            const auto* raw = reinterpret_cast<const char*>(inst);
            if (*reinterpret_cast<void* const*>(raw + abi::PYARRAY_ITEM_OFF) == view.buf &&
                view.itemsize == substrate::span_dtype_elem_bytes(ARRAY_DTYPES[i])) {
                descrs[i] = *reinterpret_cast<const void* const*>(raw + abi::PYARRAY_DESCR_OFF);
            }
            PyBuffer_Release(&view);
        }
        Py_XDECREF(inst);
        if (!descrs[i]) { Py_DECREF(cls); PyErr_Clear(); return nullptr; }
    }
    for (size_t i = 0; i < 12u; ++i) {
        s_cache.descrs[i].store(descrs[i], std::memory_order_relaxed);
    }
    PyTypeObject* exp = nullptr;
    if (!s_cache.tp.compare_exchange_strong(
            exp, reinterpret_cast<PyTypeObject*>(cls),
            std::memory_order_release, std::memory_order_acquire)) {
        Py_DECREF(cls);
    }
    return &s_cache;
}
} // namespace

PyTypeObject* array_type() noexcept {
    const ArrayDescrCache* c = ensure_array_cache();
    return c ? c->tp.load(std::memory_order_relaxed) : nullptr;
}

SpanDType classify_array_descr(const void* descr) noexcept {
    const ArrayDescrCache* c = descr ? ensure_array_cache() : nullptr;
    if (!c) return SpanDType::Invalid;
    for (size_t i = 0; i < 12u; ++i) {
        if (c->descrs[i].load(std::memory_order_relaxed) == descr) return ARRAY_DTYPES[i];
    }
    return SpanDType::Invalid;
}

SpanDType classify_array_obj(PyObject* obj) noexcept {
    const ArrayDescrCache* c = obj ? ensure_array_cache() : nullptr;
    if (!c || !Py_IS_TYPE(obj, c->tp.load(std::memory_order_relaxed))) return SpanDType::Invalid;
    return classify_array_descr(
        *reinterpret_cast<const void* const*>(reinterpret_cast<const char*>(obj) +
                                              abi::PYARRAY_DESCR_OFF));
}

} // namespace v16::core
