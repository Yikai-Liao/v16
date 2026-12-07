// SPDX-License-Identifier: MIT
#define PY_SSIZE_T_CLEAN

#include "speculative_env.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <mutex>
#include <new>

#include <dct8/lexical_arena.hpp>
#include <stria/flat_map.hpp>
#include <stria/ordered_map.hpp>

#include "cpython_core_island.hpp"
#include "py_runtime.hpp"
#include "swar_object.hpp"
#include "v16/abi_layout.hpp"
#include "v16/watcher_graph.hpp"

namespace v16 {

namespace {

inline constexpr uint8_t MAX_DICT_INVALIDATIONS = 2u;

struct CompileBudgetState {
    std::mutex mu;
    stria::flat_map<PyObject*, uint8_t> dict_inv_counts;
};

CompileBudgetState& compile_budget() noexcept {
    static auto* s = new CompileBudgetState();
    return *s;
}

template <typename Make>
PyObject* cached_py_once(std::atomic<PyObject*>& slot, Make&& make) noexcept {
    if (PyObject* p = slot.load(std::memory_order_acquire)) return p;
    PyObject* v = make();
    if (!v) { PyErr_Clear(); return nullptr; }
    return rt::publish_py_once(slot, v);
}

PyObject* cached_intern_str(std::atomic<PyObject*>& slot, const char* s) noexcept {
    return cached_py_once(slot, [s]() noexcept { return PyUnicode_InternFromString(s); });
}

bool is_foldable_leaf_depth(PyObject* val, int depth) noexcept {
    if (!val || depth > 2) return false;
    if (val == Py_None || PyBool_Check(val) || PyLong_CheckExact(val) || PyFloat_CheckExact(val) ||
        PyUnicode_CheckExact(val) || PyBytes_CheckExact(val) || PyFrozenDict_CheckExact(val) ||
        PyFunction_Check(val) || PyCFunction_Check(val) || PyType_Check(val)) return true;
    if (PyTuple_CheckExact(val) && PyTuple_GET_SIZE(val) <= 32) {
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(val); ++i) {
            if (!is_foldable_leaf_depth(PyTuple_GET_ITEM(val, i), depth + 1)) return false;
        }
        return true;
    }
    return false;
}

struct PairI64Key {
    int64_t a = 0, b = 0;
    [[nodiscard]] bool operator==(const PairI64Key& o) const noexcept { return a == o.a && b == o.b; }
};

struct PairI64Hash {
    [[nodiscard]] size_t operator()(const PairI64Key& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.a) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(k.b) + 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2);
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

} // namespace

void spec_budget_note_dict_invalidation(PyObject* d) noexcept {
    if (!d) return;
    auto& b = compile_budget();
    std::lock_guard<std::mutex> lk(b.mu);
    uint8_t& c = b.dict_inv_counts[d];
    if (c < 255u) ++c;
}

void spec_budget_forget_dict(PyObject* d) noexcept {
    if (!d) return;
    auto& b = compile_budget();
    std::lock_guard<std::mutex> lk(b.mu);
    b.dict_inv_counts.erase(d);
}

namespace {
bool spec_budget_is_dict_blacklisted(PyObject* d) noexcept {
    if (!d) return true;
    auto& b = compile_budget();
    std::lock_guard<std::mutex> lk(b.mu);
    const auto it = b.dict_inv_counts.find(d);
    return it != b.dict_inv_counts.end() && it->second >= MAX_DICT_INVALIDATIONS;
}
} // namespace

bool spec_is_foldable_leaf(PyObject* val) noexcept { return is_foldable_leaf_depth(val, 0); }

namespace {
QuasiConstResult spec_resolve_mapping_key(PyObject* container, PyObject* key, CompiledPyUnit& unit) noexcept {
    QuasiConstResult out{};
    if (!container || !key) return out;
    // 1. CPython 3.15 PEP 814 `frozendict`: 0-watcher direct constant fold!
    if (PyFrozenDict_CheckExact(container)) {
        PyObject* val = nullptr;
        const int rc = PyDict_GetItemRef(container, key, &val);
        if (rc < 0) { PyErr_Clear(); return out; }
        if (rc > 0 && val) {
            if (spec_is_foldable_leaf(val)) return {true, true, val};
            Py_DECREF(val);
        }
        return out;
    }
    // 2. Exact `dict`: anti-thrash budget + Watch-Before-Read under critical section!
    if (PyDict_CheckExact(container)) {
        if (spec_budget_is_dict_blacklisted(container)) return out;
        auto& wg = WatcherGraph::instance();
        PyObject* val = nullptr;
        if (PyUnicode_CheckExact(key)) {
            if (!wg.watched_dict_lookup(container, key, val) || !val) return out;
            if (!spec_is_foldable_leaf(val)) { Py_DECREF(val); return out; }
            Py_INCREF(key);
            unit.owned_py_refs.push_back(key);
            unit.watched_dict_keys.push_back({container, key, val});
            return {true, false, val};
        }
        if (!PyLong_CheckExact(key) || PyBool_Check(key) || !wg.watch_before_read_dict(container)) return out;
        int rc = 0;
        Py_BEGIN_CRITICAL_SECTION(container);
        rc = PyDict_GetItemRef(container, key, &val);
        Py_END_CRITICAL_SECTION();
        if (rc <= 0 || !val) { if (rc < 0) PyErr_Clear(); return out; }
        if (!spec_is_foldable_leaf(val)) { Py_DECREF(val); return out; }
        unit.watched_dicts.push_back(container);
        return {true, false, val};
    }
    return out;
}
} // namespace

QuasiConstResult spec_resolve_quasiconst_subscr(PyObject* container, PyObject* key, CompiledPyUnit& unit) noexcept {
    if (!container || !key) return {};
    if (PyTuple_CheckExact(container) && PyLong_CheckExact(key) && !PyBool_Check(key)) {
        int ov = 0;
        const long long raw_i = PyLong_AsLongLongAndOverflow(key, &ov);
        if (ov || PyErr_Occurred()) { PyErr_Clear(); return {}; }
        const Py_ssize_t n = PyTuple_GET_SIZE(container);
        Py_ssize_t idx = static_cast<Py_ssize_t>(raw_i);
        if (idx < 0) idx += n;
        if (idx >= 0 && idx < n) {
            PyObject* el = PyTuple_GET_ITEM(container, idx);
            if (spec_is_foldable_leaf(el)) return {true, true, Py_NewRef(el)};
        }
        return {};
    }
    return spec_resolve_mapping_key(container, key, unit);
}

bool spec_can_inline_callee(PyFunctionObject* fn, PyCodeObject* co, int next_depth) noexcept {
    if (!fn || !co || next_depth > 3 || !fn->func_globals || !PyDict_CheckExact(fn->func_globals)) return false;
    if (co->co_kwonlyargcount != 0 || co->co_nfreevars > 0 || co->co_ncellvars > 0 || Py_SIZE(co) > 360) return false;
    if (co->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) return false;
    return rt::for_each_bytecode<false>(co, [](const rt::DecodedBc& ins) {
        const uint8_t b = ins.base_op;
        return !(b == FOR_ITER || b == JUMP_BACKWARD || b == JUMP_BACKWARD_NO_INTERRUPT ||
                 b == PUSH_EXC_INFO || b == WITH_EXCEPT_START || b == YIELD_VALUE || b == SEND ||
                 b == IMPORT_NAME || b == DELETE_SUBSCR || b == DELETE_ATTR || b == DELETE_FAST ||
                 b == LOAD_DEREF || b == STORE_DEREF || b == DELETE_DEREF || b == MAKE_FUNCTION);
    });
}

SetterDesugarInfo spec_detect_setter_desugar(
    PyTypeObject* tp, PyObject* attr_name, int inline_depth, CompiledPyUnit& unit) noexcept {
    if (!tp || !attr_name || inline_depth >= 2 || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) return {};
    if (PyUnstable_Type_AssignVersionTag(tp) == 0) return {};
    auto& wg = WatcherGraph::instance();
    if (!wg.watch_before_read_type(tp)) return {};

    auto commit_setter = [&](PyObject* fn_obj, bool is_prop, bool owns_ref) noexcept -> SetterDesugarInfo {
        auto* sfn = reinterpret_cast<PyFunctionObject*>(fn_obj);
        auto* sco = reinterpret_cast<PyCodeObject*>(sfn->func_code);
        if (!spec_can_inline_callee(sfn, sco, inline_depth + 1) || !wg.watch_before_read_func(sfn)) {
            if (owns_ref) Py_DECREF(fn_obj);
            return {};
        }
        Py_INCREF(reinterpret_cast<PyObject*>(tp));
        unit.owned_py_refs.push_back(reinterpret_cast<PyObject*>(tp));
        if (!owns_ref) Py_INCREF(fn_obj);
        unit.owned_py_refs.push_back(fn_obj);
        unit.watched_funcs.push_back(sfn);
        return {true, is_prop, sfn, tp};
    };

    if (PyObject* descr = _PyType_Lookup(tp, attr_name); descr && Py_IS_TYPE(descr, &PyProperty_Type)) {
        PyObject* fset = PyObject_GetAttrString(descr, "fset");
        if (!fset) { PyErr_Clear(); return {}; }
        if (PyFunction_Check(fset)) return commit_setter(fset, true, true);
        Py_DECREF(fset);
        return {};
    }
    if (tp->tp_setattro != PyObject_GenericSetAttr) {
        static std::atomic<PyObject*> s_dunder_sa{nullptr};
        PyObject* sa_name = cached_intern_str(s_dunder_sa, "__setattr__");
        if (PyObject* descr = sa_name ? _PyType_Lookup(tp, sa_name) : nullptr; descr && PyFunction_Check(descr)) {
            return commit_setter(descr, false, false);
        }
    }
    return {};
}

bool spec_is_object_setattr(PyObject* fn_obj) noexcept {
    static std::atomic<PyObject*> s_obj_sa{nullptr};
    PyObject* obj_sa = cached_py_once(s_obj_sa, []() noexcept {
        return PyObject_GetAttrString(reinterpret_cast<PyObject*>(&PyBaseObject_Type), "__setattr__");
    });
    return fn_obj != nullptr && obj_sa != nullptr && fn_obj == obj_sa;
}

SpecAttrLayout spec_resolve_attr_layout(PyTypeObject* tp, PyObject* attr_name, CompiledPyUnit* unit) noexcept {
    if (!tp || !attr_name) return {};
    if ((tp->tp_flags & Py_TPFLAGS_HEAPTYPE) && !WatcherGraph::instance().watch_before_read_type(tp)) return {};
    if (unit && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
        Py_INCREF(reinterpret_cast<PyObject*>(tp));
        unit->owned_py_refs.push_back(reinterpret_cast<PyObject*>(tp));
    }
    const auto p = rt::resolve_pic_attr_layout(tp, attr_name);
    return {p.found, p.is_slot, p.can_store, p.slot_idx, p.offset};
}

namespace {
bool spec_resolve_fixed_slot_schema(PyTypeObject* tp, VirtualSchema& out_schema) noexcept {
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES)) return false;
    if (tp->tp_itemsize != 0 || tp->tp_basicsize < abi::PYOBJECT_SIZE + 8 ||
        tp->tp_basicsize > abi::PYOBJECT_SIZE + 128 || ((tp->tp_basicsize - abi::PYOBJECT_SIZE) % 8 != 0)) return false;
    const int k = static_cast<int>((tp->tp_basicsize - abi::PYOBJECT_SIZE) / 8);
    if (k < 1 || k > static_cast<int>(MAX_SROA_FIELDS) || !tp->tp_dict || !PyDict_Check(tp->tp_dict)) return false;
    int cnt = 0;
    Py_ssize_t pos = 0; PyObject* key = nullptr; PyObject* val = nullptr;
    Py_BEGIN_CRITICAL_SECTION(tp->tp_dict);
    while (PyDict_Next(tp->tp_dict, &pos, &key, &val)) {
        if (Py_TYPE(val) != &PyMemberDescr_Type) continue;
        auto* md = reinterpret_cast<PyMemberDescrObject*>(val);
        const int idx = static_cast<int>((md->d_member->offset - abi::PYOBJECT_SIZE) / 8);
        if (md->d_member->type != Py_T_OBJECT_EX || idx < 0 || idx >= k) { cnt = -1; break; }
        out_schema.field_names[idx] = key;
        out_schema.field_offs[idx] = static_cast<int32_t>(md->d_member->offset);
        out_schema.field_reps[idx] = RepKind::PyObj;
        ++cnt;
    }
    Py_END_CRITICAL_SECTION();
    if (cnt != k) return false;
    for (int i = 0; i < k; ++i) if (!out_schema.field_names[i]) return false;
    out_schema.num_fields = static_cast<uint8_t>(k);
    out_schema.is_slotted = 1u;
    return true;
}
} // namespace

bool spec_inspect_virtual_schema(PyTypeObject* tp, VirtualSchema& out_schema, CompiledPyUnit* unit) noexcept {
    out_schema = VirtualSchema{};
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || tp->tp_itemsize != 0 ||
        tp->tp_new != PyBaseObject_Type.tp_new || tp->tp_finalize != nullptr ||
        tp->tp_getattro != PyObject_GenericGetAttr ||
        v16::swar::lookup_shape(tp) != nullptr ||
        PyUnstable_Type_AssignVersionTag(tp) == 0 || !WatcherGraph::instance().watch_before_read_type(tp)) return false;

    out_schema.cls = tp;
    out_schema.tp_ver = tp->tp_version_tag;
    if (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) {
        PyObject* probe_names[MAX_SROA_FIELDS]{};
        if (tp->tp_basicsize != abi::PYOBJECT_SIZE ||
            v16::core::extract_inline_keys(tp, probe_names, static_cast<int>(MAX_SROA_FIELDS)) < 1) return false;
    } else if (!spec_resolve_fixed_slot_schema(tp, out_schema)) {
        return false;
    }
    if (unit) { Py_INCREF(reinterpret_cast<PyObject*>(tp)); unit->owned_py_refs.push_back(reinterpret_cast<PyObject*>(tp)); }
    return true;
}

} // namespace v16

// ============================================================================
// Runtime Local Dict (`stria::ordered_map`) & Heapify / CPython 3.15 Helpers
// ============================================================================

struct V16LocalDict {
    v16::LocalDictKind kind = v16::LocalDictKind::None;
    union {
        stria::ordered_map<int64_t, int64_t> i64_i64;
        stria::ordered_map<v16::PairI64Key, int64_t, v16::PairI64Hash> pair_i64;
        stria::ordered_map<v16::PairI64Key, PyObject*, v16::PairI64Hash> pair_obj;
        stria::ordered_map<int64_t, PyObject*> i64_obj;
    };

    explicit V16LocalDict(v16::LocalDictKind k) noexcept : kind(k) {
        using K = v16::LocalDictKind;
        switch (kind) {
            case K::I64ToI64:     new (&i64_i64) decltype(i64_i64)(); break;
            case K::PairI64ToI64: new (&pair_i64) decltype(pair_i64)(); break;
            case K::PairI64ToObj: new (&pair_obj) decltype(pair_obj)(); break;
            case K::I64ToObj:     new (&i64_obj) decltype(i64_obj)(); break;
            case K::None:         break;
        }
    }
    template <typename Fn>
    auto visit_const(Fn&& fn) const noexcept {
        using K = v16::LocalDictKind;
        switch (kind) {
            case K::I64ToI64:     return fn(i64_i64);
            case K::PairI64ToI64: return fn(pair_i64);
            case K::PairI64ToObj: return fn(pair_obj);
            case K::I64ToObj:     return fn(i64_obj);
            case K::None:         break;
        }
        return fn(i64_i64);
    }
    ~V16LocalDict() noexcept {
        if (kind == v16::LocalDictKind::None) return;
        using K = v16::LocalDictKind;
        auto destroy_m = [](auto& m) noexcept {
            using MapT = std::decay_t<decltype(m)>;
            if constexpr (std::is_same_v<typename MapT::mapped_type, PyObject*>)
                m.for_each([](const auto&, PyObject*& v) { Py_XDECREF(v); });
            m.~MapT();
        };
        switch (kind) {
            case K::I64ToI64:     destroy_m(i64_i64); break;
            case K::PairI64ToI64: destroy_m(pair_i64); break;
            case K::PairI64ToObj: destroy_m(pair_obj); break;
            case K::I64ToObj:     destroy_m(i64_obj); break;
            case K::None:         break;
        }
    }
};

namespace {

inline PyObject* box_ldict_key(int64_t k) noexcept { return v16::rt::fast_box_small_i64(k); }
inline PyObject* box_ldict_key(v16::PairI64Key k) noexcept {
    PyObject* t = PyTuple_New(2);
    PyObject* a = v16::rt::fast_box_small_i64(k.a);
    PyObject* b = v16::rt::fast_box_small_i64(k.b);
    if (!t || !a || !b) { Py_XDECREF(t); Py_XDECREF(a); Py_XDECREF(b); return nullptr; }
    PyTuple_SET_ITEM(t, 0, a); PyTuple_SET_ITEM(t, 1, b);
    return t;
}
inline void raise_ldict_keyerr(int64_t k) noexcept {
    if (PyObject* ko = PyLong_FromLongLong(k)) { PyErr_SetObject(PyExc_KeyError, ko); Py_DECREF(ko); }
}
inline void raise_ldict_keyerr(v16::PairI64Key k) noexcept {
    if (PyObject* kt = Py_BuildValue("(LL)", static_cast<long long>(k.a), static_cast<long long>(k.b))) {
        PyErr_SetObject(PyExc_KeyError, kt); Py_DECREF(kt);
    }
}

template <typename Map, typename Key>
int64_t ldict_get_i64(const Map& m, Key k, int64_t def_val, int64_t* found_out) noexcept {
    const int32_t idx = m.find_index(k);
    if (found_out) *found_out = (idx >= 0) ? 1 : 0;
    return (idx >= 0) ? m.value_at_index(idx) : def_val;
}

template <typename Map, typename Key>
int64_t ldict_set_i64(Map& m, Key k, int64_t val) noexcept {
    try { m.insert_or_assign(k, val); return 1; } catch (...) { PyErr_NoMemory(); return 0; }
}

template <typename Map, typename Key>
int64_t ldict_pop_i64(Map& m, Key k, int64_t def_val, int64_t* found_out) noexcept {
    const int32_t idx = m.find_index(k);
    if (idx < 0) { if (found_out) *found_out = 0; return def_val; }
    const int64_t out = m.value_at_index(idx);
    (void)m.erase(k);
    if (found_out) *found_out = 1;
    return out;
}

template <typename Map, typename Key>
int64_t ldict_del_i64(Map& m, Key k) noexcept {
    if (m.erase(k) == 0u) { raise_ldict_keyerr(k); return 0; }
    return 1;
}

template <typename Map, typename Key>
PyObject* ldict_get_obj(const Map& m, Key k, PyObject* def_obj) noexcept {
    const int32_t idx = m.find_index(k);
    if (idx < 0) {
        if (def_obj) return Py_NewRef(def_obj);
        raise_ldict_keyerr(k);
        return nullptr;
    }
    return Py_NewRef(m.value_at_index(idx));
}

template <typename Map, typename Key>
int64_t ldict_set_obj(Map& m, Key k, PyObject* val) noexcept {
    try {
        const int32_t idx = m.find_index(k);
        Py_INCREF(val);
        if (idx >= 0) {
            PyObject* old = m.value_at_index(idx);
            m.value_at_index(idx) = val;
            Py_XDECREF(old);
        } else {
            m.emplace(k, val);
        }
        return 1;
    } catch (...) { Py_XDECREF(val); PyErr_NoMemory(); return 0; }
}

template <typename Map, typename Key>
int64_t ldict_del_obj(Map& m, Key k) noexcept {
    const int32_t idx = m.find_index(k);
    if (idx < 0) { raise_ldict_keyerr(k); return 0; }
    PyObject* old = m.value_at_index(idx);
    (void)m.erase(k);
    Py_XDECREF(old);
    return 1;
}

template <typename Map>
int64_t ldict_iter_init_impl(const Map& m, V16LocalDictIterState* st) noexcept {
    using Iter = decltype(m.cbegin());
    static_assert(sizeof(Iter) <= sizeof(st->iter_buf) && std::is_trivially_copyable_v<Iter>);
    const Iter it = m.cbegin();
    std::memcpy(st->iter_buf, &it, sizeof(it));
    st->init_ver = m.version_tag();
    return 1;
}

template <typename Map, bool IsPair, bool IsObjVal>
int64_t ldict_iter_next_impl(const Map& m, V16LocalDictIterState* st) noexcept {
    if (m.version_tag() != st->init_ver) {
        PyErr_SetString(PyExc_RuntimeError, "dictionary changed size during iteration");
        return -1;
    }
    using Iter = decltype(m.cbegin());
    Iter it{};
    std::memcpy(&it, st->iter_buf, sizeof(it));
    if (it == m.cend()) return 0;
    if constexpr (IsPair) { st->k0 = it->first.a; st->k1 = it->first.b; }
    else { st->k0 = it->first; st->k1 = 0; }
    if constexpr (IsObjVal) st->val_raw = reinterpret_cast<int64_t>(it->second);
    else st->val_raw = it->second;
    ++it;
    std::memcpy(st->iter_buf, &it, sizeof(it));
    return 1;
}

template <typename Map, bool BoxVal>
void ldict_mat_map(const Map& m, PyObject* out, bool& ok) noexcept {
    m.for_each([&](const auto& k, const auto& v) {
        if (!ok) return;
        PyObject* ko = box_ldict_key(k);
        PyObject* vo = nullptr;
        if constexpr (BoxVal) vo = v16::rt::fast_box_small_i64(v);
        else vo = v;
        if (!ko || !vo || PyDict_SetItem(out, ko, vo) < 0) ok = false;
        Py_XDECREF(ko);
        if constexpr (BoxVal) Py_XDECREF(vo);
    });
}

PyObject* call_method_i64(PyObject* obj, std::atomic<PyObject*>& nm_slot, const char* nm, int64_t arg) noexcept {
    PyObject* nmo = v16::cached_intern_str(nm_slot, nm);
    PyObject* io = nmo ? v16::rt::fast_box_small_i64(arg) : nullptr;
    if (!io) return nullptr;
    PyObject* r = PyObject_CallMethodOneArg(obj, nmo, io);
    Py_DECREF(io);
    return r;
}

} // namespace

extern "C" {

V16LocalDict* v16_rt_ldict_new(int64_t kind_raw) noexcept {
    try { return new V16LocalDict(static_cast<v16::LocalDictKind>(kind_raw)); }
    catch (...) { PyErr_NoMemory(); return nullptr; }
}

void v16_rt_ldict_destroy(V16LocalDict* d) noexcept { delete d; }

int64_t v16_rt_ldict_len(const V16LocalDict* d) noexcept {
    if (!d || d->kind == v16::LocalDictKind::None) return 0;
    return d->visit_const([](const auto& m) noexcept { return static_cast<int64_t>(m.size()); });
}

int64_t v16_rt_ldict_iter_init(const V16LocalDict* d, V16LocalDictIterState* st) noexcept {
    if (!d || !st || d->kind == v16::LocalDictKind::None) return 0;
    std::memset(st, 0, sizeof(*st));
    return d->visit_const([st](const auto& m) noexcept { return ldict_iter_init_impl(m, st); });
}

int64_t v16_rt_ldict_pair_i64_get(const V16LocalDict* d, int64_t k0, int64_t k1, int64_t def_val, int64_t* found_out) noexcept {
    return ldict_get_i64(d->pair_i64, v16::PairI64Key{k0, k1}, def_val, found_out);
}
int64_t v16_rt_ldict_pair_i64_set(V16LocalDict* d, int64_t k0, int64_t k1, int64_t val) noexcept {
    return ldict_set_i64(d->pair_i64, v16::PairI64Key{k0, k1}, val);
}
int64_t v16_rt_ldict_pair_i64_pop(V16LocalDict* d, int64_t k0, int64_t k1, int64_t def_val, int64_t* found_out) noexcept {
    return ldict_pop_i64(d->pair_i64, v16::PairI64Key{k0, k1}, def_val, found_out);
}
int64_t v16_rt_ldict_pair_i64_contains(const V16LocalDict* d, int64_t k0, int64_t k1) noexcept {
    const v16::PairI64Key k{k0, k1};
    return ((d->kind == v16::LocalDictKind::PairI64ToObj ? d->pair_obj.find_index(k) : d->pair_i64.find_index(k)) >= 0) ? 1 : 0;
}
int64_t v16_rt_ldict_pair_i64_del(V16LocalDict* d, int64_t k0, int64_t k1) noexcept {
    return ldict_del_i64(d->pair_i64, v16::PairI64Key{k0, k1});
}
int64_t v16_rt_ldict_pair_i64_next(const V16LocalDict* d, V16LocalDictIterState* st) noexcept {
    return (d->kind == v16::LocalDictKind::PairI64ToObj)
               ? ldict_iter_next_impl<decltype(d->pair_obj), true, true>(d->pair_obj, st)
               : ldict_iter_next_impl<decltype(d->pair_i64), true, false>(d->pair_i64, st);
}
PyObject* v16_rt_ldict_pair_obj_get(const V16LocalDict* d, int64_t k0, int64_t k1, PyObject* def_obj) noexcept {
    return ldict_get_obj(d->pair_obj, v16::PairI64Key{k0, k1}, def_obj);
}
int64_t v16_rt_ldict_pair_obj_set(V16LocalDict* d, int64_t k0, int64_t k1, PyObject* val) noexcept {
    return ldict_set_obj(d->pair_obj, v16::PairI64Key{k0, k1}, val);
}
int64_t v16_rt_ldict_pair_obj_del(V16LocalDict* d, int64_t k0, int64_t k1) noexcept {
    return ldict_del_obj(d->pair_obj, v16::PairI64Key{k0, k1});
}

int64_t v16_rt_ldict_i64_get(const V16LocalDict* d, int64_t k, int64_t def_val, int64_t* found_out) noexcept {
    return ldict_get_i64(d->i64_i64, k, def_val, found_out);
}
int64_t v16_rt_ldict_i64_set(V16LocalDict* d, int64_t k, int64_t val) noexcept { return ldict_set_i64(d->i64_i64, k, val); }
int64_t v16_rt_ldict_i64_pop(V16LocalDict* d, int64_t k, int64_t def_val, int64_t* found_out) noexcept {
    return ldict_pop_i64(d->i64_i64, k, def_val, found_out);
}
int64_t v16_rt_ldict_i64_contains(const V16LocalDict* d, int64_t k) noexcept {
    return ((d->kind == v16::LocalDictKind::I64ToObj ? d->i64_obj.find_index(k) : d->i64_i64.find_index(k)) >= 0) ? 1 : 0;
}
int64_t v16_rt_ldict_i64_del(V16LocalDict* d, int64_t k) noexcept { return ldict_del_i64(d->i64_i64, k); }
int64_t v16_rt_ldict_i64_next(const V16LocalDict* d, V16LocalDictIterState* st) noexcept {
    return (d->kind == v16::LocalDictKind::I64ToObj)
               ? ldict_iter_next_impl<decltype(d->i64_obj), false, true>(d->i64_obj, st)
               : ldict_iter_next_impl<decltype(d->i64_i64), false, false>(d->i64_i64, st);
}
PyObject* v16_rt_ldict_i64_obj_get(const V16LocalDict* d, int64_t k, PyObject* def_obj) noexcept {
    return ldict_get_obj(d->i64_obj, k, def_obj);
}
int64_t v16_rt_ldict_i64_obj_set(V16LocalDict* d, int64_t k, PyObject* val) noexcept { return ldict_set_obj(d->i64_obj, k, val); }
int64_t v16_rt_ldict_i64_obj_del(V16LocalDict* d, int64_t k) noexcept { return ldict_del_obj(d->i64_obj, k); }

PyObject* v16_rt_ldict_materialize(const V16LocalDict* d) noexcept {
    if (!d) return PyDict_New();
    PyObject* out = _PyDict_NewPresized(static_cast<Py_ssize_t>(v16_rt_ldict_len(d)));
    if (!out) return nullptr;
    bool ok = true;
    if (d->kind != v16::LocalDictKind::None) {
        d->visit_const([&](const auto& m) noexcept {
            using ValT = typename std::decay_t<decltype(m)>::mapped_type;
            ldict_mat_map<std::decay_t<decltype(m)>, std::is_same_v<ValT, int64_t>>(m, out, ok);
            return 0;
        });
    }
    if (!ok) { Py_DECREF(out); return nullptr; }
    return out;
}

// 2-Phase OOM-safe Stadler PEA HeapifyOp: empty GC-safe shell first, then zero-alloc field wiring.
PyObject* v16_rt_heapify_obj(PyTypeObject* tp, PyObject* const* names, PyObject* const* fields, int64_t k) noexcept {
    PyObject* obj = v16_rt_alloc_heap_obj(tp);
    if (!obj) return nullptr;
    bool all_non_null = true;
    for (int64_t i = 0; i < k; ++i) if (!fields[i]) { all_non_null = false; break; }
    if (all_non_null && v16::core::init_inline_values(obj, tp, names, fields, k)) return obj;
    for (int64_t i = 0; i < k; ++i) {
        if (fields[i] && PyObject_GenericSetAttr(obj, names[i], fields[i]) < 0) { Py_DECREF(obj); return nullptr; }
    }
    return obj;
}

PyObject* v16_rt_unary_neg(PyObject* a) noexcept { return PyNumber_Negative(a); }
PyObject* v16_rt_unary_inv(PyObject* a) noexcept { return PyNumber_Invert(a); }
int64_t v16_rt_del_subscr(PyObject* c, PyObject* k) noexcept {
    return (PyDict_CheckExact(c) ? PyDict_DelItem(c, k) : PyObject_DelItem(c, k)) == 0 ? 1 : 0;
}
int64_t v16_rt_del_attr(PyObject* o, PyObject* name) noexcept { return PyObject_DelAttr(o, name) == 0 ? 1 : 0; }
PyObject* v16_rt_make_function(PyObject* code_obj, PyObject* globals) noexcept { return PyFunction_New(code_obj, globals); }
PyObject* v16_rt_list_pop_last(PyObject* lst_o) noexcept {
#if !defined(Py_GIL_DISABLED)
    if (PyList_CheckExact(lst_o)) {
        const Py_ssize_t n = PyList_GET_SIZE(lst_o);
        if (n <= 0) { PyErr_SetString(PyExc_IndexError, "pop from empty list"); return nullptr; }
        auto* lst = reinterpret_cast<PyListObject*>(lst_o);
        PyObject* item = lst->ob_item[n - 1];
        Py_SET_SIZE(lst, n - 1);
        return item;
    }
#endif
    return PyObject_CallMethod(lst_o, "pop", nullptr);
}
PyObject* v16_rt_list_pop_idx(PyObject* lst_o, int64_t idx) noexcept {
    static std::atomic<PyObject*> s_pop{nullptr};
    return call_method_i64(lst_o, s_pop, "pop", idx);
}
int64_t v16_rt_bytearray_append(PyObject* ba_o, int64_t byte_val) noexcept {
#if !defined(Py_GIL_DISABLED)
    if (PyByteArray_CheckExact(ba_o) && byte_val >= 0 && byte_val <= 255) {
        const Py_ssize_t n = PyByteArray_GET_SIZE(ba_o);
        if (PyByteArray_Resize(ba_o, n + 1) < 0) return 0;
        PyByteArray_AS_STRING(ba_o)[n] = static_cast<char>(byte_val);
        return 1;
    }
#endif
    static std::atomic<PyObject*> s_app{nullptr};
    PyObject* r = call_method_i64(ba_o, s_app, "append", byte_val);
    if (!r) return 0;
    Py_DECREF(r);
    return 1;
}
int64_t v16_rt_list_sort(PyObject* lst_o, PyObject* key_o, PyObject* rev_o) noexcept {
    const int has_key = (key_o != nullptr && key_o != Py_None) ? 1 : 0;
    const int rv = (!rev_o || rev_o == Py_False) ? 0 : ((rev_o == Py_True) ? 1 : PyObject_IsTrue(rev_o));
    if (rv < 0) return 0;

    auto slow_sort = [&]() noexcept -> int64_t {
        if (!has_key && rv == 0 && PyList_CheckExact(lst_o)) return PyList_Sort(lst_o) == 0 ? 1 : 0;
        static PyObject* s_sort = PyUnicode_InternFromString("sort");
        static PyObject* kw_both = Py_BuildValue("(ss)", "key", "reverse");
        static PyObject* kw_key = Py_BuildValue("(s)", "key");
        static PyObject* kw_rev = Py_BuildValue("(s)", "reverse");
        if (!s_sort || !kw_both || !kw_key || !kw_rev) return 0;
        PyObject* r_bool = rv ? Py_True : Py_False;
        PyObject* res = nullptr;
        if (has_key && rv != 0) {
            PyObject* va[4] = {nullptr, lst_o, key_o, r_bool};
            res = PyObject_VectorcallMethod(s_sort, va + 1, 1u | PY_VECTORCALL_ARGUMENTS_OFFSET, kw_both);
        } else if (has_key) {
            PyObject* va[3] = {nullptr, lst_o, key_o};
            res = PyObject_VectorcallMethod(s_sort, va + 1, 1u | PY_VECTORCALL_ARGUMENTS_OFFSET, kw_key);
        } else {
            PyObject* va[3] = {nullptr, lst_o, r_bool};
            res = PyObject_VectorcallMethod(s_sort, va + 1, 1u | PY_VECTORCALL_ARGUMENTS_OFFSET, kw_rev);
        }
        if (!res) return 0;
        Py_DECREF(res);
        return 1;
    };

#if !defined(Py_GIL_DISABLED)
    if (!PyList_CheckExact(lst_o)) return slow_sort();
    const Py_ssize_t n = PyList_GET_SIZE(lst_o);
    if (n <= 1) return has_key ? slow_sort() : 1;
    if (static_cast<uint64_t>(n) > 0x7FFFFFFFULL) return slow_sort();

    auto* lst = reinterpret_cast<PyListObject*>(lst_o);
    const size_t un = static_cast<size_t>(n);
    auto map_f64 = [&](double d) noexcept -> uint64_t {
        if (rv) d = -d;
        if (d == 0.0) d = 0.0;
        const uint64_t u = std::bit_cast<uint64_t>(d);
        return u ^ (static_cast<uint64_t>(static_cast<int64_t>(u) >> 63) | 0x8000000000000000ULL);
    };
    auto map_i64 = [&](int64_t iv) noexcept -> uint64_t {
        const uint64_t u = static_cast<uint64_t>(iv) ^ 0x8000000000000000ULL;
        return rv ? ~u : u;
    };
    auto fast_pylong_i64 = [](PyObject* o, int64_t& out) noexcept -> bool {
        if (!PyLong_CheckExact(o)) return false;
#if !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
        const uintptr_t lv = *reinterpret_cast<const uintptr_t*>(reinterpret_cast<const char*>(o) + v16::abi::PYLONG_LV_TAG_OFF);
        if (lv < 16u) {
            const int64_t d0 = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(o) + v16::abi::PYLONG_OB_DIGIT_OFF);
            const uintptr_t sign = lv & 3u;
            out = (sign == 1u) ? 0 : ((sign == 2u) ? -d0 : d0);
            return true;
        }
#endif
        int ov = 0;
        const long long v = PyLong_AsLongLongAndOverflow(o, &ov);
        if (ov || (v == -1 && PyErr_Occurred())) { PyErr_Clear(); return false; }
        out = static_cast<int64_t>(v);
        return true;
    };
    auto finish_radix = [&](PyObject** saved_items, Py_ssize_t saved_alloc, uint64_t* skeys, uint32_t* perm,
                            uint64_t diff_bits, bool already_sorted, dct8::lexical_scope& sc) noexcept -> bool {
        if (!already_sorted) {
            uint32_t* fin_p = perm;
            if (un < 64u) {
                for (size_t i = 1; i < un; ++i) {
                    const uint64_t kv = skeys[i];
                    const uint32_t pv = perm[i];
                    size_t j = i;
                    while (j > 0 && skeys[j - 1] > kv) { skeys[j] = skeys[j - 1]; perm[j] = perm[j - 1]; --j; }
                    skeys[j] = kv; perm[j] = pv;
                }
            } else {
                auto sk_tmp = sc.alloc_array<uint64_t>(un);
                auto pm_tmp = sc.alloc_array<uint32_t>(un);
                if (sk_tmp.empty() || pm_tmp.empty()) return false;
                uint64_t *ck = skeys, *nk = sk_tmp.data();
                uint32_t *cp = perm, *np = pm_tmp.data();
                for (int b = 0; b < 8; ++b) {
                    const int sh = b * 8;
                    if (((diff_bits >> sh) & 0xFFULL) == 0ULL) continue;
                    uint32_t cnt[256]{};
                    for (size_t i = 0; i < un; ++i) ++cnt[(ck[i] >> sh) & 0xFFu];
                    uint32_t sum = 0;
                    for (int c = 0; c < 256; ++c) { const uint32_t t = cnt[c]; cnt[c] = sum; sum += t; }
                    for (size_t i = 0; i < un; ++i) {
                        const uint32_t d = cnt[(ck[i] >> sh) & 0xFFu]++;
                        nk[d] = ck[i]; np[d] = cp[i];
                    }
                    std::swap(ck, nk); std::swap(cp, np);
                }
                fin_p = cp;
            }
            auto it_tmp = sc.alloc_array<PyObject*>(un);
            if (it_tmp.empty()) return false;
            for (size_t i = 0; i < un; ++i) it_tmp[i] = saved_items[fin_p[i]];
            std::memcpy(saved_items, it_tmp.data(), un * sizeof(PyObject*));
        }
        lst->ob_item = saved_items;
        Py_SET_SIZE(lst, n);
        lst->allocated = saved_alloc;
        return true;
    };

    if (has_key && PyFunction_Check(key_o)) {
        std::shared_ptr<v16::CompiledPyUnit> unit;
        if (v16::ensure_1arg_jit_unit(reinterpret_cast<PyFunctionObject*>(key_o), lst->ob_item[0], unit) &&
            unit && unit->has_inner_exec && (unit->unboxed_1arg_kind == 1u || unit->unboxed_1arg_kind == 2u)) {
            dct8::lexical_scope sc;
            auto skeys = sc.alloc_array<uint64_t>(un);
            auto perm = sc.alloc_array<uint32_t>(un);
            if (!skeys.empty() && !perm.empty()) {
                PyObject** const saved_items = lst->ob_item;
                const Py_ssize_t saved_alloc = lst->allocated;
                lst->ob_item = nullptr; Py_SET_SIZE(lst, 0); lst->allocated = 0;

                const bool is_f64 = (unit->unboxed_1arg_kind == 2u);
                auto fn_i64 = unit->exec_handle.entry_as<int64_t (*)(PyObject*, PyObject*, int64_t*)>(1);
                auto fn_f64 = unit->exec_handle.entry_as<double (*)(PyObject*, PyObject*, int64_t*)>(1);
                uint64_t diff_bits = 0, prev_u = 0;
                bool sorted = true, fast_ok = true;

                for (size_t i = 0; i < un; ++i) {
                    int64_t bail = 0;
                    uint64_t u = 0;
                    if (is_f64) {
                        const double dv = fn_f64(saved_items[i], key_o, &bail);
                        if (bail == 0 && std::isnan(dv)) bail = 1;
                        if (bail == 0) u = map_f64(dv);
                    } else {
                        const int64_t iv = fn_i64(saved_items[i], key_o, &bail);
                        if (bail == 0) u = map_i64(iv);
                    }
                    if (lst->ob_item != nullptr || Py_SIZE(lst) != 0) {
                        PyObject** mut = lst->ob_item; const Py_ssize_t mn = Py_SIZE(lst);
                        lst->ob_item = saved_items; Py_SET_SIZE(lst, n); lst->allocated = saved_alloc;
                        for (Py_ssize_t j = 0; j < mn; ++j) Py_DECREF(mut[j]);
                        PyMem_Free(mut);
                        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "list modified during sort");
                        return 0;
                    }
                    if (bail < 0) {
                        lst->ob_item = saved_items; Py_SET_SIZE(lst, n); lst->allocated = saved_alloc;
                        return 0;
                    }
                    if (bail > 0) { fast_ok = false; break; }
                    skeys[i] = u; perm[i] = static_cast<uint32_t>(i);
                    if (i > 0) { diff_bits |= (u ^ prev_u); if (u < prev_u) sorted = false; }
                    prev_u = u;
                }
                if (fast_ok && finish_radix(saved_items, saved_alloc, skeys.data(), perm.data(), diff_bits, sorted, sc)) return 1;
                lst->ob_item = saved_items; Py_SET_SIZE(lst, n); lst->allocated = saved_alloc;
            }
        }
    } else if (!has_key) {
        PyObject* const first = lst->ob_item[0];
        dct8::lexical_scope sc;
        if (PyLong_CheckExact(first) || PyFloat_CheckExact(first)) {
            const bool want_f = PyFloat_CheckExact(first);
            auto skeys = sc.alloc_array<uint64_t>(un);
            auto perm = sc.alloc_array<uint32_t>(un);
            if (!skeys.empty() && !perm.empty()) {
                PyObject** const saved_items = lst->ob_item;
                const Py_ssize_t saved_alloc = lst->allocated;
                uint64_t diff_bits = 0, prev_u = 0;
                bool sorted = true, ok = true;
                for (size_t i = 0; i < un; ++i) {
                    PyObject* it = saved_items[i];
                    uint64_t u = 0;
                    if (want_f) {
                        if (!PyFloat_CheckExact(it) || std::isnan(PyFloat_AS_DOUBLE(it))) { ok = false; break; }
                        u = map_f64(PyFloat_AS_DOUBLE(it));
                    } else {
                        int64_t iv = 0;
                        if (!fast_pylong_i64(it, iv)) { ok = false; break; }
                        u = map_i64(iv);
                    }
                    skeys[i] = u; perm[i] = static_cast<uint32_t>(i);
                    if (i > 0) { diff_bits |= (u ^ prev_u); if (u < prev_u) sorted = false; }
                    prev_u = u;
                }
                if (ok && finish_radix(saved_items, saved_alloc, skeys.data(), perm.data(), diff_bits, sorted, sc)) return 1;
            }
        } else if (PyTuple_CheckExact(first)) {
            const Py_ssize_t ar = PyTuple_GET_SIZE(first);
            if (ar >= 2 && ar <= 4) {
                struct TupKey { int64_t c[4]; uint32_t idx; };
                auto tkeys = sc.alloc_array<TupKey>(un);
                auto it_tmp = sc.alloc_array<PyObject*>(un);
                if (!tkeys.empty() && !it_tmp.empty()) {
                    PyObject** const saved_items = lst->ob_item;
                    bool ok = true;
                    for (size_t i = 0; i < un && ok; ++i) {
                        PyObject* t = saved_items[i];
                        if (!PyTuple_CheckExact(t) || PyTuple_GET_SIZE(t) != ar) { ok = false; break; }
                        tkeys[i] = {{0, 0, 0, 0}, static_cast<uint32_t>(i)};
                        for (Py_ssize_t k = 0; k < ar; ++k)
                            if (!fast_pylong_i64(PyTuple_GET_ITEM(t, k), tkeys[i].c[k])) { ok = false; break; }
                    }
                    if (ok) {
                        std::sort(tkeys.begin(), tkeys.end(), [&](const TupKey& a, const TupKey& b) noexcept {
                            for (Py_ssize_t k = 0; k < ar; ++k)
                                if (a.c[k] != b.c[k]) return rv ? (a.c[k] > b.c[k]) : (a.c[k] < b.c[k]);
                            return a.idx < b.idx;
                        });
                        for (size_t i = 0; i < un; ++i) it_tmp[i] = saved_items[tkeys[i].idx];
                        std::memcpy(saved_items, it_tmp.data(), un * sizeof(PyObject*));
                        return 1;
                    }
                }
            }
        }
    }
#endif
    return slow_sort();
}

int64_t v16_rt_dealloc_cold(PyObject* o) noexcept { if (o) _Py_Dealloc(o); return 0; }

} // extern "C"
