#pragma once

// ============================================================================
// Python 3.15+ Verified Layout Authority, PEP 649 Hints, PEP 659 IC & C-ABI
// ============================================================================

#define PY_SSIZE_T_CLEAN
#include "v16/abi_layout.hpp"
#include "cpython_core_island.hpp"
#include "external_span.hpp"
#include "ic_recipe.hpp"
#include "swar_object.hpp"
#include "v16/flat_ssa.hpp"

#include <opcode_ids.h>
#include <structmember.h>

#include "substrate/parallel_exec.hpp"
#include "substrate/simd_witness.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace v16::rt {

// Layout invariants live in single-authority `v16/abi_layout.hpp` (GIL 3.15 + 3.15t).

// Zero-copy UTF-8 view into a CPython `str` (ideal for interned `co_names` keys).
inline std::string_view py_unicode_sv(PyObject* o) noexcept {
    if (!o || !PyUnicode_Check(o)) return {};
    Py_ssize_t sz = 0;
    const char* p = PyUnicode_AsUTF8AndSize(o, &sz);
    if (!p || sz < 0) {
        PyErr_Clear();
        return {};
    }
    return std::string_view(p, static_cast<size_t>(sz));
}

// Single-authority CPython 3.15+ wordcode decoder (`EXTENDED_ARG` + PEP 659 caches).
// `pc` is the logical start offset (including any `EXTENDED_ARG` prefix, matching all
// CPython jump targets); `cache_ptr` points immediately after the real opcode word;
// `npc` is the offset after inline cache words (base for relative jump offsets).
// When `NeedLine == false`, line-table decoding is skipped completely; when
// `NeedLine == true`, an O(N) monotonic `PyCodeAddressRange` cursor is used.
struct DecodedBc {
    Py_ssize_t pc = 0;
    Py_ssize_t npc = 0;
    uint8_t raw_op = 0;
    uint8_t base_op = 0;
    int arg = 0;
    const v16::core::CoreCodeUnit* cache_ptr = nullptr;
    uint32_t py_line = 0;
};

template <bool NeedLine = false, typename Fn>
inline bool for_each_bytecode(PyCodeObject* co, Fn&& cb) {
    if (!co) return false;
    Py_ssize_t len = 0;
    const v16::core::CoreCodeUnit* bc = v16::core::code_units(co, len);
    if (!bc) return false;
    const uint8_t* deopt_tbl = v16::core::opcode_deopt_table();
    const uint8_t* caches_tbl = v16::core::opcode_caches_table();
    v16::core::CoreLineCursor lr{};
    if constexpr (NeedLine) {
        v16::core::line_cursor_init(co, lr);
    }
    Py_ssize_t prefix_pc = -1;
    uint32_t ext = 0;
    for (Py_ssize_t cur = 0; cur < len;) {
        const uint8_t rop = bc[cur].code;
        const uint8_t bop = deopt_tbl[rop];
        if (bop == EXTENDED_ARG) {
            if (prefix_pc < 0) prefix_pc = cur;
            ext = (ext | uint32_t(bc[cur].arg)) << 8;
            ++cur;
            continue;
        }
        const Py_ssize_t logical_pc = (prefix_pc >= 0) ? prefix_pc : cur;
        const int full_arg = int(ext | uint32_t(bc[cur].arg));
        const Py_ssize_t next_pc = cur + 1 + caches_tbl[bop];
        uint32_t py_line = 0;
        if constexpr (NeedLine) {
            py_line = v16::core::line_cursor_advance(lr, int32_t(cur * 2), int32_t(co->co_firstlineno));
        }
        DecodedBc ins{logical_pc, next_pc, rop, bop, full_arg, bc + cur + 1, py_line};
        prefix_pc = -1;
        ext = 0;
        if (!cb(ins)) return false;
        cur = next_pc;
    }
    return true;
}

inline constexpr int64_t SMALL_INT_MIN = -5;
inline constexpr int64_t SMALL_INT_MAX = 256;
inline constexpr size_t SMALL_INT_COUNT = static_cast<size_t>(SMALL_INT_MAX - SMALL_INT_MIN + 1);

inline PyObject* publish_py_once(std::atomic<PyObject*>& slot, PyObject* val) noexcept {
    if (!val) return slot.load(std::memory_order_acquire);
    PyObject* exp = nullptr;
    if (slot.compare_exchange_strong(exp, val, std::memory_order_release, std::memory_order_acquire)) return val;
    Py_DECREF(val);
    return exp;
}

inline PyObject* get_common_const(int idx) noexcept {
    struct CommonConstTable {
        PyObject* tbl[32] = {};
        int count = 0;
    };
    static std::atomic<const CommonConstTable*> s_cache{nullptr};
    const CommonConstTable* cache = s_cache.load(std::memory_order_acquire);
    if (!cache) {
        auto* built = new (std::nothrow) CommonConstTable{};
        if (!built) return nullptr;
        if (PyObject* mod = PyImport_ImportModule("opcode")) {
            if (PyObject* lst = PyObject_GetAttrString(mod, "_common_constants")) {
                if (PySequence_Check(lst)) {
                    Py_ssize_t n = PySequence_Size(lst);
                    for (Py_ssize_t i = 0; i < n && i < 32; ++i) {
                        built->tbl[built->count++] = PySequence_GetItem(lst, i);
                    }
                }
                Py_DECREF(lst);
            }
            Py_DECREF(mod);
        }
        PyErr_Clear();
        const CommonConstTable* exp = nullptr;
        if (s_cache.compare_exchange_strong(exp, built, std::memory_order_release, std::memory_order_acquire)) {
            cache = built;
        } else {
            for (int i = 0; i < built->count; ++i) Py_XDECREF(built->tbl[i]);
            delete built;
            cache = exp;
        }
    }
    return (cache && idx >= 0 && idx < cache->count) ? cache->tbl[idx] : nullptr;
}

inline PyObject* const* fast_small_int_table() noexcept {
    static const std::array<PyObject*, SMALL_INT_COUNT> TBL = []() noexcept {
        std::array<PyObject*, SMALL_INT_COUNT> arr{};
        for (int64_t i = SMALL_INT_MIN; i <= SMALL_INT_MAX; ++i) {
            arr[static_cast<size_t>(i - SMALL_INT_MIN)] = PyLong_FromLong(static_cast<long>(i));
        }
        return arr;
    }();
    return TBL.data();
}

inline PyObject* const* fast_ascii_char_table() noexcept {
    static const std::array<PyObject*, 256> TBL = []() noexcept {
        std::array<PyObject*, 256> arr{};
        for (int i = 0; i < 256; ++i) arr[static_cast<size_t>(i)] = PyUnicode_FromOrdinal(i);
        return arr;
    }();
    return TBL.data();
}

inline PyObject* fast_box_small_i64(int64_t v) noexcept {
    if (v >= SMALL_INT_MIN && v <= SMALL_INT_MAX) {
        return Py_NewRef(fast_small_int_table()[static_cast<size_t>(v - SMALL_INT_MIN)]);
    }
    return PyLong_FromLongLong(v);
}

inline bool instance_has_no_shadowing_attr(PyObject* self, PyTypeObject* tp, PyObject* name) noexcept {
    return v16::core::instance_has_no_shadowing_attr(self, tp, name);
}

struct PicAttrLayout {
    bool found = false;
    bool is_slot = false;
    bool can_store = false;
    uint16_t slot_idx = 0;
    int32_t offset = 0;
};

inline PicAttrLayout resolve_pic_attr_layout(PyTypeObject* tp, PyObject* name) noexcept {
    const auto c = v16::core::resolve_pic_attr_layout(tp, name);
    return {c.found, c.is_slot, c.can_store, c.slot_idx, c.offset};
}

inline PyTypeObject* get_array_type() noexcept {
    static std::atomic<PyObject*> s_cached{nullptr};
    if (PyObject* cached = s_cached.load(std::memory_order_acquire)) return reinterpret_cast<PyTypeObject*>(cached);
    if (PyObject* m = PyImport_ImportModule("array")) {
        PyObject* c = PyObject_GetAttrString(m, "array");
        Py_DECREF(m);
        if (c && PyType_Check(c)) return reinterpret_cast<PyTypeObject*>(publish_py_once(s_cached, c));
        Py_XDECREF(c);
    }
    PyErr_Clear();
    return reinterpret_cast<PyTypeObject*>(s_cached.load(std::memory_order_acquire));
}

// PEP 649 / 749 Lazy Annotation Reader (`annotationlib.Format.FORWARDREF = 3`)
// Lock-free atomic publication avoids holding any C++ lock across Python import/STW.
inline PyObject* get_annotations_forwardref(PyObject* obj) noexcept {
    static std::atomic<PyObject*> s_get_ann_fn{nullptr}, s_fmt_fwd{nullptr}, s_kwn_format{nullptr};
    PyObject* get_ann_fn = s_get_ann_fn.load(std::memory_order_acquire);
    PyObject* fmt_fwd = s_fmt_fwd.load(std::memory_order_acquire);
    PyObject* kwn_format = s_kwn_format.load(std::memory_order_acquire);
    if (!get_ann_fn || !fmt_fwd || !kwn_format) {
        if (PyObject* mod = PyImport_ImportModule("annotationlib")) {
            get_ann_fn = publish_py_once(s_get_ann_fn, PyObject_GetAttrString(mod, "get_annotations"));
            fmt_fwd = publish_py_once(s_fmt_fwd, PyLong_FromLong(3));
            kwn_format = publish_py_once(s_kwn_format, Py_BuildValue("(s)", "format"));
            Py_DECREF(mod);
        }
        PyErr_Clear();
    }
    if (!get_ann_fn || !fmt_fwd || !kwn_format) return nullptr;
    PyObject* args[2] = {obj, fmt_fwd};
    PyObject* res = PyObject_Vectorcall(get_ann_fn, args, 1, kwn_format);
    if (!res) { PyErr_Clear(); return nullptr; }
    if (!PyDict_Check(res)) { Py_DECREF(res); return nullptr; }
    return res;
}

inline ParamHint classify_hint_obj(PyObject* h) noexcept {
    if (!h) return {};
    if (h == reinterpret_cast<PyObject*>(&PyBool_Type)) return {HintKind::Bool, &PyBool_Type};
    if (h == reinterpret_cast<PyObject*>(&PyLong_Type)) return {HintKind::Int64, &PyLong_Type};
    if (h == reinterpret_cast<PyObject*>(&PyFloat_Type)) return {HintKind::Float64, &PyFloat_Type};
    if (h == reinterpret_cast<PyObject*>(&PyBytes_Type) || h == reinterpret_cast<PyObject*>(&PyByteArray_Type))
        return {HintKind::BytesBuf, reinterpret_cast<PyTypeObject*>(h)};
    if (h == reinterpret_cast<PyObject*>(&PyMemoryView_Type)) return {HintKind::Buffer1DF64, &PyMemoryView_Type};
    if (PyType_Check(h)) {
        auto* tp = reinterpret_cast<PyTypeObject*>(h);
        if (tp->tp_flags & Py_TPFLAGS_HEAPTYPE) return {HintKind::ExactClass, tp};
        return {};
    }
    // GenericAlias e.g. `list[float]`, `list[int]`
    PyObject* orig = PyObject_GetAttrString(h, "__origin__");
    if (!orig) { PyErr_Clear(); return {}; }
    ParamHint out{};
    if (orig == reinterpret_cast<PyObject*>(&PyList_Type)) {
        if (PyObject* ga = PyObject_GetAttrString(h, "__args__")) {
            if (PyTuple_Check(ga) && PyTuple_GET_SIZE(ga) == 1) {
                PyObject* e = PyTuple_GET_ITEM(ga, 0);
                if (e == reinterpret_cast<PyObject*>(&PyFloat_Type)) out = {HintKind::ListF64, &PyList_Type};
                else if (e == reinterpret_cast<PyObject*>(&PyLong_Type)) out = {HintKind::ListI64, &PyList_Type};
            }
            Py_DECREF(ga);
        } else PyErr_Clear();
    }
    Py_DECREF(orig);
    return out;
}

// PEP 659 Inline Cache Snapshot (non-authoritative speculative hints; guarded by tp_version_tag!)
// Authority: CPython 3.15+ `_PyAttrCache` / `_PyLoadMethodCache` (`pycore_code.h`).
// Drift protection: verified live at module import by `verify_cpython_ic_contract()`.
struct IcAttrHint { bool valid = false, is_slot = false; uint32_t tp_ver = 0; int32_t byte_offset = 0; };
struct IcMethHint { bool valid = false; uint32_t tp_ver = 0; PyFunctionObject* fn = nullptr; };

inline std::atomic<bool>& ic_contract_ok() noexcept {
    static std::atomic<bool> ok{true};
    return ok;
}

inline IcAttrHint read_ic_attr(uint8_t rop, const v16::core::CoreCodeUnit* cache_ptr) noexcept {
    if (!ic_contract_ok().load(std::memory_order_relaxed)) return {};
    const auto h = v16::core::read_ic_attr(rop, cache_ptr);
    return {h.valid, h.is_slot, h.tp_ver, h.byte_offset};
}

inline IcMethHint read_ic_method(uint8_t rop, const v16::core::CoreCodeUnit* cache_ptr) noexcept {
    if (!ic_contract_ok().load(std::memory_order_relaxed)) return {};
    const auto m = v16::core::read_ic_method(rop, cache_ptr);
    return {m.valid, m.tp_ver, m.fn};
}

inline bool verify_cpython_ic_contract(std::string& out_detail) noexcept {
    PyObject* ns = PyDict_New();
    if (!ns) { PyErr_Clear(); out_detail = "dict_alloc_failed"; ic_contract_ok().store(false); return false; }
    PyDict_SetItemString(ns, "__builtins__", PyEval_GetBuiltins());
    static const char* kProbeSrc =
        "class _IcInline:\n"
        "    def __init__(self, a, b):\n"
        "        self.a = a\n"
        "        self.b = b\n"
        "    def get_b(self):\n"
        "        return self.b\n"
        "class _IcSlot:\n"
        "    __slots__ = ('a', 'b')\n"
        "    def __init__(self, a, b):\n"
        "        self.a = a\n"
        "        self.b = b\n"
        "def _probe(pi, ps):\n"
        "    return (pi.b, ps.b, pi.get_b())\n"
        "_pi = _IcInline(101, 'sentinel_inline')\n"
        "_ps = _IcSlot(202, 'sentinel_slot')\n"
        "for _ in range(32):\n"
        "    _probe(_pi, _ps)\n";
    PyObject* run_res = PyRun_String(kProbeSrc, Py_file_input, ns, ns);
    if (!run_res) { PyErr_Clear(); Py_DECREF(ns); out_detail = "probe_exec_failed"; ic_contract_ok().store(false); return false; }
    Py_DECREF(run_res);

    PyObject* fn = PyDict_GetItemString(ns, "_probe");
    PyObject* pi = PyDict_GetItemString(ns, "_pi");
    PyObject* ps = PyDict_GetItemString(ns, "_ps");
    bool saw_inline = false, saw_slot = false, saw_meth = false;
    bool ok = fn && PyFunction_Check(fn) && pi && ps;
    if (ok) {
        PyObject* exp_ib = PyObject_GetAttrString(pi, "b");
        PyObject* exp_sb = PyObject_GetAttrString(ps, "b");
        auto* co = reinterpret_cast<PyCodeObject*>(reinterpret_cast<PyFunctionObject*>(fn)->func_code);
        Py_ssize_t clen = 0;
        const v16::core::CoreCodeUnit* bc = v16::core::code_units(co, clen);
        const uint8_t* deopt_tbl = v16::core::opcode_deopt_table();
        const uint8_t* caches_tbl = v16::core::opcode_caches_table();
        for (Py_ssize_t pc = 0; bc && pc < clen && ok;) {
            const uint8_t rop = bc[pc].code;
            const uint8_t b = deopt_tbl[rop];
            if (rop == LOAD_ATTR_INSTANCE_VALUE) {
                IcAttrHint h = rt::read_ic_attr(rop, &bc[pc + 1]);
                const int32_t exp_off = int32_t(Py_TYPE(pi)->tp_basicsize + abi::PYDICTV_VALUES_OFF + 1 * sizeof(PyObject*));
                PyObject* actual = h.valid ? *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(pi) + h.byte_offset) : nullptr;
                if (!h.valid || h.is_slot || h.tp_ver != Py_TYPE(pi)->tp_version_tag || h.byte_offset != exp_off || actual != exp_ib) {
                    ok = false; out_detail = "LOAD_ATTR_INSTANCE_VALUE_DRIFT";
                } else saw_inline = true;
            } else if (rop == LOAD_ATTR_SLOT) {
                IcAttrHint h = rt::read_ic_attr(rop, &bc[pc + 1]);
                PyObject* actual = h.valid ? *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(ps) + h.byte_offset) : nullptr;
                if (!h.valid || !h.is_slot || h.tp_ver != Py_TYPE(ps)->tp_version_tag || h.byte_offset < abi::PYOBJECT_SIZE || actual != exp_sb) {
                    ok = false; out_detail = "LOAD_ATTR_SLOT_DRIFT";
                } else saw_slot = true;
            } else if (rop == LOAD_ATTR_METHOD_WITH_VALUES) {
                IcMethHint m = rt::read_ic_method(rop, &bc[pc + 1]);
                if (!m.valid || m.tp_ver != Py_TYPE(pi)->tp_version_tag || !m.fn) {
                    ok = false; out_detail = "LOAD_ATTR_METHOD_DRIFT";
                } else saw_meth = true;
            }
            pc += 1 + caches_tbl[b];
        }
        Py_XDECREF(exp_ib);
        Py_XDECREF(exp_sb);
    }
    Py_DECREF(ns);
    if (ok && (!saw_inline || !saw_slot || !saw_meth)) {
        ok = false;
        out_detail = "PEP659_SPECIALIZATION_INACTIVE";
    }
    if (ok) out_detail = "verified_py315_pep659";
    ic_contract_ok().store(ok, std::memory_order_release);
    return ok;
}

inline int64_t& tls_rec_depth() noexcept { thread_local int64_t d = 0; return d; }

#if !defined(Py_GIL_DISABLED)
struct PicUnitRetireState {
    uint32_t depth = 0;
    std::vector<std::shared_ptr<v16::CompiledPyUnit>> deferred;

    __attribute__((noinline)) void flush() noexcept {
        std::vector<std::shared_ptr<v16::CompiledPyUnit>> tmp;
        tmp.swap(deferred);
        PyObject* exc = PyErr_GetRaisedException();
        tmp.clear();
        if (exc) PyErr_SetRaisedException(exc);
    }
    void retire(std::shared_ptr<v16::CompiledPyUnit>& hold) noexcept {
        if (!hold) return;
        if (depth > 0u) deferred.push_back(std::move(hold));
        else hold.reset();
    }
};
inline PicUnitRetireState& pic_retire_state() noexcept {
    static thread_local PicUnitRetireState st;
    return st;
}
#endif

inline int64_t store_f64_slot_ptr(PyObject** sp, double d) noexcept {
    PyObject* old = *sp;
#if !defined(Py_GIL_DISABLED)
    if (old && PyFloat_CheckExact(old) && Py_REFCNT(old) == 1) {
        reinterpret_cast<PyFloatObject*>(old)->ob_fval = d;
        return 1;
    }
#endif
    PyObject* nf = PyFloat_FromDouble(d);
    if (!nf) return 0;
    *sp = nf;
    Py_XDECREF(old);
    return 1;
}

inline int64_t watched_dict_lookup_i64(PyObject* d, int64_t key, bool set_keyerr, int64_t def_val, int64_t* out_ok) noexcept {
    if (out_ok) *out_ok = 0;
    PyObject* ko = PyLong_FromLongLong(key);
    if (!ko) { if (!set_keyerr) PyErr_Clear(); return def_val; }
    PyObject* vo = nullptr;
    const int rc = PyDict_GetItemRef(d, ko, &vo);
    if (rc <= 0 || !vo) {
        if (rc == 0 && set_keyerr) PyErr_SetObject(PyExc_KeyError, ko);
        else if (rc < 0 && !set_keyerr) PyErr_Clear();
        Py_DECREF(ko);
        return def_val;
    }
    Py_DECREF(ko);
    int ov = 0;
    const long long out = PyLong_AsLongLongAndOverflow(vo, &ov);
    Py_DECREF(vo);
    if (ov != 0 || (out == -1 && PyErr_Occurred())) { if (!set_keyerr) PyErr_Clear(); return def_val; }
    if (out_ok) *out_ok = 1;
    return static_cast<int64_t>(out);
}

#if !defined(Py_GIL_DISABLED)
inline v16::AttrPicEntry* lookup_attr_pic_entry(v16::AttrPicSite* site, PyTypeObject* tp, bool for_store) noexcept {
    const uint32_t ver = tp->tp_version_tag;
    if (__builtin_expect(ver == 0u, 0)) return nullptr;
    for (int i = 0; i < 4; ++i) {
        auto& e = site->entries[i];
        if (e.tp == nullptr) {
            if (!v16::ic::populate_attr_pic_entry(*site, i, tp, for_store)) return nullptr;
            return &e;
        }
        if (e.tp == tp) {
            if (__builtin_expect(e.tp_ver != ver, 0) && !v16::ic::populate_attr_pic_entry(*site, i, tp, for_store)) return nullptr;
            return &e;
        }
    }
    return nullptr;
}

inline void clear_meth_pic_native(v16::MethPicEntry& e) noexcept {
    e.native_entry = nullptr;
    e.unit_ptr = nullptr;
    pic_retire_state().retire(e.unit_hold);
}

inline PyObject* exec_meth_pic_native(
    v16::MethPicEntry& e, PyObject* const* args, int64_t total_args, PyObject* kwnames) noexcept {
    PyFunctionObject* fn_cur = e.fn;
    vectorcallfunc orig_vc = e.orig_vectorcall ? e.orig_vectorcall : e.unit_ptr->orig_vectorcall;
    int64_t bcode = 0;
    auto& rtls = pic_retire_state();
    ++rtls.depth;
    PyObject* res = e.native_entry(args, total_args, reinterpret_cast<void*>(fn_cur), &bcode);
    if (--rtls.depth == 0u && __builtin_expect(!rtls.deferred.empty(), 0)) rtls.flush();
    if (__builtin_expect(res != nullptr, 1)) return res;
    if (bcode == 0) return nullptr;
    PyErr_Clear();
    clear_meth_pic_native(e);
    e.expected_nargs = -2;
    return orig_vc ? orig_vc(reinterpret_cast<PyObject*>(fn_cur), args, size_t(total_args), kwnames)
                   : v16::call_orig_vectorcall(fn_cur, args, size_t(total_args), kwnames);
}
#else
inline int32_t swar_unshadowed_slot(PyTypeObject* tp, PyObject* name, const v16::swar::SwarShapeDescriptor*& out_shape) noexcept {
    if (!v16::swar::has_swar_setattro(tp)) return -1;
    out_shape = v16::swar::lookup_shape(tp);
    if (!out_shape || !v16::swar::is_shape_unshadowed(tp, out_shape)) return -1;
    return out_shape->find_slot(name);
}
#endif

} // namespace v16::rt

// ============================================================================
// Orthogonal C-ABI Runtime Primitives Called by Native Unified64 Code
// ============================================================================
extern "C" {

inline int64_t v16_rt_raise_rec_error() noexcept {
    PyErr_SetString(PyExc_RecursionError, "maximum recursion depth exceeded");
    return 0;
}

inline int64_t v16_rt_unpack_seq(PyObject* seq, PyObject** out, int64_t expected_n) noexcept {
    if (PyTuple_CheckExact(seq) || PyList_CheckExact(seq)) {
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        if (n != expected_n) {
            PyErr_Format(PyExc_ValueError,
                         n < expected_n ? "not enough values to unpack (expected %lld, got %zd)"
                                        : "too many values to unpack (expected %lld)",
                         (long long)expected_n, n);
            return 0;
        }
        PyObject** items = PySequence_Fast_ITEMS(seq);
        for (int64_t i = 0; i < expected_n; ++i) out[i] = Py_NewRef(items[i]);
        return 1;
    }
    PyObject* it = PyObject_GetIter(seq);
    if (!it) return 0;
    auto fail_it = [&](int64_t n_dec) noexcept -> int64_t {
        for (int64_t k = 0; k < n_dec; ++k) Py_DECREF(out[k]);
        return 0;
    };
    for (int64_t i = 0; i < expected_n; ++i) {
        PyObject* item = PyIter_Next(it);
        if (!item) {
            if (!PyErr_Occurred())
                PyErr_Format(PyExc_ValueError, "not enough values to unpack (expected %lld, got %lld)", (long long)expected_n, (long long)i);
            Py_DECREF(it);
            return fail_it(i);
        }
        out[i] = item;
    }
    PyObject* extra = PyIter_Next(it);
    Py_DECREF(it);
    if (extra) {
        Py_DECREF(extra);
        PyErr_Format(PyExc_ValueError, "too many values to unpack (expected %lld)", (long long)expected_n);
        return fail_it(expected_n);
    }
    return PyErr_Occurred() ? fail_it(expected_n) : 1;
}
inline int64_t v16_rt_clear_pyslots(PyObject** slots, int64_t n) noexcept {
    for (int64_t i = 0; i < n; ++i) {
        PyObject* o = slots[i];
        slots[i] = nullptr;
        if ((reinterpret_cast<uintptr_t>(o) & 1u) == 0u) Py_XDECREF(o);
    }
    return 0;
}
inline PyObject* v16_rt_get_iter(PyObject* seq) noexcept { return PyObject_GetIter(seq); }
inline PyObject* v16_rt_iter_next(PyObject* it) noexcept {
    PyObject* nxt = (*Py_TYPE(it)->tp_iternext)(it);
    if (nxt) return nxt;
    if (PyErr_Occurred()) {
        if (PyErr_ExceptionMatches(PyExc_StopIteration)) { PyErr_Clear(); return reinterpret_cast<PyObject*>(uintptr_t(1)); }
        return nullptr;
    }
    return reinterpret_cast<PyObject*>(uintptr_t(1));
}

inline int64_t v16_rt_unbox_i64_slow(PyObject* o, int64_t* ok) noexcept {
    int ovf = 0; long long v = PyLong_AsLongLongAndOverflow(o, &ovf);
    if (ovf || (v == -1 && PyErr_Occurred())) { PyErr_Clear(); *ok = 0; return 0; }
    *ok = 1; return int64_t(v);
}
inline PyObject* v16_rt_box_i64(int64_t v) noexcept { return PyLong_FromLongLong(v); }
inline PyObject* v16_rt_incref(PyObject* o) noexcept {
    if ((reinterpret_cast<uintptr_t>(o) & 1u) == 0u) Py_XINCREF(o);
    return o;
}
inline int64_t v16_rt_decref(PyObject* o) noexcept {
    if ((reinterpret_cast<uintptr_t>(o) & 1u) == 0u) Py_XDECREF(o);
    return 0;
}

inline int64_t v16_rt_floordiv_i64(int64_t a, int64_t b) noexcept {
    if (b == -1) return (a == INT64_MIN) ? 0 : -a; // Caller guards (a == INT64_MIN && b == -1)
    int64_t q = a / b, r = a % b;
    if (r && ((r ^ b) < 0)) --q;
    return q;
}
inline int64_t v16_rt_mod_i64(int64_t a, int64_t b) noexcept {
    if (b == -1) return 0; // Avoids INT64_MIN % -1 UB/SIGFPE
    int64_t r = a % b;
    if (r && ((r ^ b) < 0)) r += b;
    return r;
}
inline double v16_rt_float_floordiv(double a, double b) noexcept {
    // Exact Stock CPython `float_divmod` floor-quotient algorithm (Objects/floatobject.c)
    double mod = std::fmod(a, b);
    double div = (a - mod) / b;
    if (mod != 0.0) {
        if ((b < 0.0) != (mod < 0.0)) {
            mod += b;
            div -= 1.0;
        }
    }
    if (div != 0.0) {
        double floordiv = std::floor(div);
        if (div - floordiv > 0.5) floordiv += 1.0;
        return floordiv;
    }
    return std::copysign(0.0, a / b);
}
inline double v16_rt_pow_f64(double a, double b, int64_t* status_out) noexcept {
    *status_out = 0;
    if (b == 0.0) return 1.0;
    if (a == 0.0 && b < 0.0 && std::isfinite(b)) { PyErr_SetString(PyExc_ZeroDivisionError, "zero to a negative power"); *status_out = 1; return 0.0; }
    if (a < 0.0 && std::isfinite(a) && std::isfinite(b) && b != std::floor(b)) { *status_out = 2; return 0.0; }
    const double r = std::pow(a, b);
    if (std::isinf(r) && std::isfinite(a) && std::isfinite(b)) { PyErr_SetString(PyExc_OverflowError, "(34, 'Result too large')"); *status_out = 1; return 0.0; }
    return r;
}
inline double v16_rt_math_pow(double a, double b, int64_t* err_out) noexcept {
    *err_out = 0;
    if (b == 0.0 || a == 1.0 || (a == -1.0 && std::isinf(b))) return 1.0;
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    if ((a == 0.0 && b < 0.0) || (a < 0.0 && std::isfinite(a) && std::isfinite(b) && b != std::floor(b))) {
        PyErr_SetString(PyExc_ValueError, "math domain error"); *err_out = 1; return 0.0;
    }
    const double r = std::pow(a, b);
    if (std::isinf(r) && std::isfinite(a) && std::isfinite(b)) { PyErr_SetString(PyExc_OverflowError, "math range error"); *err_out = 1; return 0.0; }
    return r;
}
inline int64_t v16_rt_raise_overflow() noexcept {
    PyErr_SetString(PyExc_OverflowError, "(34, 'Result too large')");
    return 0;
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
inline double v16_rt_sum_ieee_f64(double acc, const double* src, int64_t n) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = acc + src[i];
        acc = acc + src[i + 1];
        acc = acc + src[i + 2];
        acc = acc + src[i + 3];
    }
    for (; i < n; ++i) {
        acc = acc + src[i];
    }
    return acc;
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
inline double v16_rt_dot_ieee_f64(double acc, const double* a, const double* b, int64_t n) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const double p0 = a[i] * b[i];
        const double p1 = a[i + 1] * b[i + 1];
        const double p2 = a[i + 2] * b[i + 2];
        const double p3 = a[i + 3] * b[i + 3];
        acc = acc + p0;
        acc = acc + p1;
        acc = acc + p2;
        acc = acc + p3;
    }
    for (; i < n; ++i) {
        const double p = a[i] * b[i];
        acc = acc + p;
    }
    return acc;
}
inline PyObject* v16_rt_exc_save() noexcept { return PyErr_GetRaisedException(); }
inline int64_t v16_rt_exc_restore(PyObject* exc) noexcept {
    if (exc) {
        if (PyErr_Occurred()) Py_DECREF(exc);
        else PyErr_SetRaisedException(exc);
    }
    return 0;
}
inline PyObject* v16_rt_call_self_native(
    v16::CompiledPyUnit* unit, PyObject* fn_obj, PyObject* const* args, int64_t nargs) noexcept {
    auto call_orig = [&]() noexcept {
        return v16::call_orig_vectorcall(reinterpret_cast<PyFunctionObject*>(fn_obj), args, static_cast<size_t>(nargs), nullptr);
    };
    auto& depth = v16::rt::tls_rec_depth();
    if (__builtin_expect(!unit || !unit->self_native_fn || depth >= 900 ||
                         unit->hot.valid_flag.load(std::memory_order_relaxed) == 0u, 0)) return call_orig();
    ++depth;
    int64_t sub_bail = 0;
    PyObject* res = reinterpret_cast<v16::JitNativeEntryFn>(unit->self_native_fn)(args, nargs, fn_obj, &sub_bail);
    --depth;
    if (__builtin_expect(sub_bail != 0, 0)) { PyErr_Clear(); return call_orig(); }
    return res;
}
inline int64_t v16_rt_method_unshadowed(PyObject* self, PyObject* name) noexcept {
    PyTypeObject* tp = Py_TYPE(self);
    if (v16::swar::has_swar_getattro(tp)) {
        const auto* shape = v16::swar::lookup_shape(tp);
        return (shape && v16::swar::instance_slot_unshadowed(self, shape, shape->find_slot(name))) ? 1 : 0;
    }
    return v16::rt::instance_has_no_shadowing_attr(self, tp, name) ? 1 : 0;
}

inline int64_t v16_rt_raise_exc(PyObject* exc) noexcept {
    if (!exc) PyErr_SetString(PyExc_RuntimeError, "V16 raised error");
    else if (PyExceptionInstance_Check(exc)) PyErr_SetObject(PyObject_Type(exc), exc);
    else if (PyExceptionClass_Check(exc)) PyErr_SetNone(exc);
    else PyErr_SetObject(PyExc_Exception, exc);
    return 0;
}

inline int64_t v16_rt_list_all_exact_f64(PyObject* o) noexcept {
    if (!o || !PyList_CheckExact(o)) return 0;
    const Py_ssize_t n = PyList_GET_SIZE(o);
    PyObject** items = reinterpret_cast<PyListObject*>(o)->ob_item;
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (Py_TYPE(items[i]) != &PyFloat_Type) return 0;
    }
    return 1;
}
inline int64_t v16_rt_list2d_all_exact_f64(PyObject* o) noexcept {
    if (!o || !PyList_CheckExact(o)) return 0;
    const Py_ssize_t n = PyList_GET_SIZE(o);
    PyObject** rows = reinterpret_cast<PyListObject*>(o)->ob_item;
    for (Py_ssize_t i = 0; i < n; ++i) if (!v16_rt_list_all_exact_f64(rows[i])) return 0;
    return 1;
}
inline int64_t v16_rt_list_all_exact_tuple_i64(PyObject* o, int64_t arity) noexcept {
    if (!o || !PyList_CheckExact(o) || arity <= 0 || arity > 8) return 0;
    const Py_ssize_t n = PyList_GET_SIZE(o);
    if (n > 65536) return 0;
    PyObject** items = reinterpret_cast<PyListObject*>(o)->ob_item;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* t = items[i];
        if (!t || !PyTuple_CheckExact(t) || PyTuple_GET_SIZE(t) != arity) return 0;
        for (Py_ssize_t j = 0; j < arity; ++j) {
            PyObject* el = PyTuple_GET_ITEM(t, j);
            if (!el || !PyLong_CheckExact(el)) return 0;
            int ovf = 0;
            const long long v = PyLong_AsLongLongAndOverflow(el, &ovf);
            if (ovf != 0 || v < -(1LL << 20) || v > (1LL << 20)) return 0;
        }
    }
    return 1;
}
inline int64_t v16_rt_dict_all_exact_prim(PyObject* o) noexcept {
    if (!o || !PyDict_CheckExact(o)) return 0;
    auto is_prim = [](PyObject* x) noexcept {
        if (!x) return false;
        PyTypeObject* tp = Py_TYPE(x);
        return tp == &PyLong_Type || tp == &PyFloat_Type || tp == &PyUnicode_Type ||
               tp == &PyBytes_Type || tp == &PyBool_Type || x == Py_None;
    };
    int64_t ok = 1;
    Py_BEGIN_CRITICAL_SECTION(o);
    Py_ssize_t pos = 0;
    PyObject *k = nullptr, *v = nullptr;
    while (PyDict_Next(o, &pos, &k, &v)) {
        if (!is_prim(k) || !is_prim(v)) { ok = 0; break; }
    }
    Py_END_CRITICAL_SECTION();
    return ok;
}
inline int64_t v16_rt_list_store_f64_slow(PyObject* lo, int64_t idx, uint64_t bits) noexcept {
    double d = 0.0; std::memcpy(&d, &bits, 8);
    return v16::rt::store_f64_slot_ptr(&reinterpret_cast<PyListObject*>(lo)->ob_item[idx], d);
}
inline int64_t v16_rt_slot_store_f64_slow(PyObject* o, int64_t off, uint64_t bits) noexcept {
    double d = 0.0; std::memcpy(&d, &bits, 8);
    return v16::rt::store_f64_slot_ptr(reinterpret_cast<PyObject**>(reinterpret_cast<char*>(o) + off), d);
}
inline int64_t v16_rt_watched_dict_get_i64(PyObject* d, int64_t key, int64_t def_val) noexcept {
    return v16::rt::watched_dict_lookup_i64(d, key, false, def_val, nullptr);
}
inline int64_t v16_rt_watched_dict_subscr_i64(PyObject* d, int64_t key, int64_t* out_ok) noexcept {
    return v16::rt::watched_dict_lookup_i64(d, key, true, 0, out_ok);
}
inline int64_t v16_rt_slot_store_i64_slow(PyObject* o, int64_t off, int64_t val) noexcept {
    PyObject* ni = v16::rt::fast_box_small_i64(val);
    if (!ni) return 0;
    auto* sl = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(o) + off);
    PyObject* old = *sl;
    *sl = ni;
    Py_XDECREF(old);
    return 1;
}
inline int64_t v16_rt_raise_keyerror() noexcept {
    PyErr_SetString(PyExc_KeyError, "key not found");
    return 0;
}
inline int64_t v16_rt_str_eq_ascii1(PyObject* s, int64_t ch_and_neg) noexcept {
    const bool neg = (ch_and_neg & 256) != 0;
    const bool const_lhs = (ch_and_neg & 512) != 0;
    const uint8_t ch = static_cast<uint8_t>(ch_and_neg & 0xFF);
    if (s && PyUnicode_CheckExact(s)) {
        const bool eq = (PyUnicode_GET_LENGTH(s) == 1 && PyUnicode_KIND(s) == 1 && PyUnicode_1BYTE_DATA(s)[0] == ch);
        return (eq ^ neg) ? 1 : 0;
    }
    if (s == Py_None) return neg ? 1 : 0;
    if (!s) return neg ? 1 : 0;
    PyObject* cobj = PyUnicode_FromOrdinal(static_cast<int>(ch));
    if (!cobj) return -1;
    const int r = PyObject_RichCompareBool(const_lhs ? cobj : s, const_lhs ? s : cobj, neg ? Py_NE : Py_EQ);
    Py_DECREF(cobj);
    return static_cast<int64_t>(r);
}
inline int64_t v16_rt_str_in_ascii7(PyObject* s, uint64_t packed) noexcept {
    const uint64_t cnt = packed & 7ULL;
    const bool neg = ((packed >> 3u) & 1ULL) != 0ULL;
    if (s && PyUnicode_CheckExact(s)) {
        bool hit = false;
        if (PyUnicode_GET_LENGTH(s) == 1 && PyUnicode_KIND(s) == 1) {
            const uint8_t c = PyUnicode_1BYTE_DATA(s)[0];
            uint64_t p = packed >> 8u;
            for (uint64_t i = 0; i < cnt; ++i, p >>= 8u) {
                if (c == static_cast<uint8_t>(p & 0xFFu)) { hit = true; break; }
            }
        }
        return (hit ^ neg) ? 1 : 0;
    }
    if (s == Py_None) return neg ? 1 : 0;
    if (!s) return neg ? 1 : 0;
    bool hit = false;
    uint64_t p = packed >> 8u;
    for (uint64_t i = 0; i < cnt; ++i, p >>= 8u) {
        PyObject* cobj = PyUnicode_FromOrdinal(static_cast<int>(p & 0xFFu));
        if (!cobj) return -1;
        const int r = PyObject_RichCompareBool(cobj, s, Py_EQ);
        Py_DECREF(cobj);
        if (r < 0) return -1;
        if (r > 0) { hit = true; break; }
    }
    return (hit ^ neg) ? 1 : 0;
}

inline PyObject* v16_rt_subscr(PyObject* c, PyObject* k) noexcept {
    if (PyDict_CheckExact(c)) {
        PyObject* r = PyDict_GetItemWithError(c, k);
        if (r) return Py_NewRef(r);
        if (PyErr_Occurred()) return nullptr;
    }
    return PyObject_GetItem(c, k);
}
inline int64_t v16_rt_store_subscr(PyObject* c, PyObject* k, PyObject* v) noexcept {
    if (PyDict_CheckExact(c)) return PyDict_SetItem(c, k, v) == 0 ? 1 : 0;
    return PyObject_SetItem(c, k, v) == 0 ? 1 : 0;
}
inline int64_t v16_rt_generic_setattr(PyObject* o, PyObject* name, PyObject* v) noexcept {
    return PyObject_GenericSetAttr(o, name, v) == 0 ? 1 : 0;
}

inline PyObject* v16_rt_binop(int64_t op, PyObject* a, PyObject* b) noexcept {
    switch (op) {
        case 0:  return PyNumber_Add(a, b);            case 13: return PyNumber_InPlaceAdd(a, b);
        case 1:  return PyNumber_And(a, b);            case 14: return PyNumber_InPlaceAnd(a, b);
        case 2:  return PyNumber_FloorDivide(a, b);    case 15: return PyNumber_InPlaceFloorDivide(a, b);
        case 3:  return PyNumber_Lshift(a, b);         case 16: return PyNumber_InPlaceLshift(a, b);
        case 4:  return PyNumber_MatrixMultiply(a, b); case 17: return PyNumber_InPlaceMatrixMultiply(a, b);
        case 5:  return PyNumber_Multiply(a, b);       case 18: return PyNumber_InPlaceMultiply(a, b);
        case 6:  return PyNumber_Remainder(a, b);      case 19: return PyNumber_InPlaceRemainder(a, b);
        case 7:  return PyNumber_Or(a, b);             case 20: return PyNumber_InPlaceOr(a, b);
        case 8:  return PyNumber_Power(a, b, Py_None); case 21: return PyNumber_InPlacePower(a, b, Py_None);
        case 9:  return PyNumber_Rshift(a, b);         case 22: return PyNumber_InPlaceRshift(a, b);
        case 10: return PyNumber_Subtract(a, b);       case 23: return PyNumber_InPlaceSubtract(a, b);
        case 11: return PyNumber_TrueDivide(a, b);     case 24: return PyNumber_InPlaceTrueDivide(a, b);
        case 12: return PyNumber_Xor(a, b);            case 25: return PyNumber_InPlaceXor(a, b);
        case 26: return v16_rt_subscr(a, b);
        default: PyErr_SetString(PyExc_SystemError, "unknown binop"); return nullptr;
    }
}

inline int64_t v16_rt_richcmp(PyObject* a, PyObject* b, int64_t op) noexcept {
    PyObject* res = PyObject_RichCompare(a, b, int(op));
    if (!res) return -1;
    int t = PyObject_IsTrue(res);
    Py_DECREF(res);
    return (t < 0) ? -1 : int64_t(t);
}
inline PyObject* v16_rt_richcmp_obj(PyObject* a, PyObject* b, int64_t op) noexcept {
    return PyObject_RichCompare(a, b, int(op));
}
inline PyObject* v16_rt_f64_to_int(double x) noexcept {
    return PyLong_FromDouble(x);
}
inline int64_t v16_rt_raise_div0() noexcept {
    PyErr_SetString(PyExc_ZeroDivisionError, "division by zero");
    return 0;
}
inline int64_t v16_rt_raise_neg_shift() noexcept {
    PyErr_SetString(PyExc_ValueError, "negative shift count");
    return 0;
}
inline int64_t v16_rt_raise_math_domain() noexcept {
    PyErr_SetString(PyExc_ValueError, "math domain error");
    return 0;
}
inline int64_t v16_rt_raise_unbound(PyObject* name) noexcept {
    PyErr_Format(PyExc_UnboundLocalError, "cannot access local variable '%U' where it is not associated with a value", name);
    return 0;
}
inline int64_t v16_rt_contains(PyObject* seq, PyObject* item, int64_t invert) noexcept {
    int r = PySequence_Contains(seq, item);
    if (r < 0) return -1;
    return int64_t(invert ? !r : r);
}
inline int64_t v16_rt_truthy(PyObject* o) noexcept {
    if ((reinterpret_cast<uintptr_t>(o) & 1u) != 0u) return reinterpret_cast<uintptr_t>(o) != 1u ? 1 : 0;
    if (o == Py_True) return 1;
    if (o == Py_False || o == Py_None) return 0;
    int r = PyObject_IsTrue(o);
    return (r < 0) ? -1 : int64_t(r);
}

inline constexpr int64_t V16_SMI63_MIN = -(1LL << 62);
inline constexpr int64_t V16_SMI63_MAX = (1LL << 62) - 1;
[[nodiscard]] inline constexpr bool v16_fits_smi63(int64_t v) noexcept { return v >= V16_SMI63_MIN && v <= V16_SMI63_MAX; }
[[nodiscard]] inline constexpr uint64_t v16_encode_smi63(int64_t v) noexcept { return (static_cast<uint64_t>(v) << 1u) | 1ULL; }
[[nodiscard]] inline constexpr int64_t v16_decode_smi63(uint64_t raw) noexcept { return static_cast<int64_t>(raw) >> 1; }

inline uint64_t v16_rt_tag_owned_obj(PyObject* o) noexcept {
    if (!o) return 0u;
    if (Py_TYPE(o) == &PyLong_Type) {
        int ov = 0;
        const long long v = PyLong_AsLongLongAndOverflow(o, &ov);
        if (!ov && !(v == -1 && PyErr_Occurred()) && v16_fits_smi63(static_cast<int64_t>(v))) {
            Py_DECREF(o);
            return v16_encode_smi63(static_cast<int64_t>(v));
        }
        PyErr_Clear();
    }
    return reinterpret_cast<uint64_t>(o);
}

inline uint64_t v16_rt_tag_pyobj(PyObject* o) noexcept {
    if (!o) return 0u;
    if (Py_TYPE(o) == &PyLong_Type) {
        int ov = 0;
        const long long v = PyLong_AsLongLongAndOverflow(o, &ov);
        if (!ov && !(v == -1 && PyErr_Occurred()) && v16_fits_smi63(static_cast<int64_t>(v)))
            return v16_encode_smi63(static_cast<int64_t>(v));
        PyErr_Clear();
    }
    return reinterpret_cast<uint64_t>(Py_NewRef(o));
}

inline PyObject* v16_rt_box_tagged(uint64_t tv) noexcept {
    if ((tv & 1u) != 0u) return v16::rt::fast_box_small_i64(v16_decode_smi63(tv));
    return tv ? Py_NewRef(reinterpret_cast<PyObject*>(tv)) : nullptr;
}

inline uint64_t v16_rt_tagged_binop_cold(uint64_t a, uint64_t b, int64_t op) noexcept {
    if ((a & b & 1u) != 0u) {
        const int64_t x = v16_decode_smi63(a), y = v16_decode_smi63(b);
        const int64_t base = (op >= 13 && op <= 25) ? (op - 13) : op;
        if (base == 2) {
            if (y == 0) { v16_rt_raise_div0(); return 0u; }
            __int128 q = static_cast<__int128>(x) / static_cast<__int128>(y);
            const __int128 r = static_cast<__int128>(x) % static_cast<__int128>(y);
            if (r != 0 && ((r < 0) != (y < 0))) --q;
            if (q >= V16_SMI63_MIN && q <= V16_SMI63_MAX) return v16_encode_smi63(static_cast<int64_t>(q));
            return reinterpret_cast<uint64_t>(PyLong_FromLongLong(static_cast<int64_t>(q)));
        }
        if (base == 6) {
            if (y == 0) { v16_rt_raise_div0(); return 0u; }
            return v16_encode_smi63(v16_rt_mod_i64(x, y));
        }
        if (base == 3) {
            if (y < 0) { v16_rt_raise_neg_shift(); return 0u; }
            if (x == 0) return v16_encode_smi63(0);
            if (y < 63) {
                const __int128 s = static_cast<__int128>(x) << y;
                if (s >= V16_SMI63_MIN && s <= V16_SMI63_MAX) return v16_encode_smi63(static_cast<int64_t>(s));
                if (s >= INT64_MIN && s <= INT64_MAX) return reinterpret_cast<uint64_t>(PyLong_FromLongLong(static_cast<int64_t>(s)));
            }
        }
    }
    PyObject* oa = v16_rt_box_tagged(a);
    if (!oa) return 0u;
    PyObject* ob = v16_rt_box_tagged(b);
    if (!ob) { Py_DECREF(oa); return 0u; }
    if (op == 27 || op == 28) {
        const int cr = PyObject_RichCompareBool(oa, ob, (op == 27) ? Py_LT : Py_GT);
        if (cr < 0) { Py_DECREF(oa); Py_DECREF(ob); return 0u; }
        PyObject* res = Py_NewRef(cr > 0 ? oa : ob);
        Py_DECREF(oa); Py_DECREF(ob);
        return v16_rt_tag_owned_obj(res);
    }
    PyObject* res = v16_rt_binop(op, oa, ob);
    Py_DECREF(oa); Py_DECREF(ob);
    return v16_rt_tag_owned_obj(res);
}

inline uint64_t v16_rt_tagged_unary_cold(uint64_t a, int64_t kind) noexcept {
    PyObject* oa = v16_rt_box_tagged(a);
    if (!oa) return 0u;
    PyObject* res = (kind == 0) ? PyNumber_Negative(oa) : (kind == 1) ? PyNumber_Invert(oa) : PyNumber_Absolute(oa);
    Py_DECREF(oa);
    return v16_rt_tag_owned_obj(res);
}

inline int64_t v16_rt_tagged_cmp_cold(uint64_t a, uint64_t b, int64_t cmp_op) noexcept {
    PyObject* oa = v16_rt_box_tagged(a);
    if (!oa) return -1;
    PyObject* ob = v16_rt_box_tagged(b);
    if (!ob) { Py_DECREF(oa); return -1; }
    const int64_t r = v16_rt_richcmp(oa, ob, cmp_op);
    Py_DECREF(oa); Py_DECREF(ob);
    return r;
}

inline double v16_rt_as_f64_total(PyObject* o, int64_t* err_out) noexcept {
    *err_out = 0;
    if ((reinterpret_cast<uintptr_t>(o) & 1u) != 0u) return static_cast<double>(v16_decode_smi63(reinterpret_cast<uint64_t>(o)));
    if (PyFloat_CheckExact(o)) return PyFloat_AS_DOUBLE(o);
    const double d = PyFloat_AsDouble(o);
    if (d == -1.0 && PyErr_Occurred()) { *err_out = 1; return 0.0; }
    return d;
}

inline int64_t v16_rt_unbox_index_total(uint64_t tv, int64_t* err_out) noexcept {
    *err_out = 0;
    if ((tv & 1u) != 0u) return v16_decode_smi63(tv);
    const Py_ssize_t idx = PyNumber_AsSsize_t(reinterpret_cast<PyObject*>(tv), PyExc_IndexError);
    if (idx == -1 && PyErr_Occurred()) { *err_out = 1; return 0; }
    return static_cast<int64_t>(idx);
}

inline int64_t v16_rt_bytearray_append_any(PyObject* ba_o, uint64_t tv) noexcept {
#if !defined(Py_GIL_DISABLED)
    if (PyByteArray_CheckExact(ba_o)) {
        int64_t bv = -1;
        if ((tv & 1u) != 0u) bv = v16_decode_smi63(tv);
        else if (PyObject* vo = reinterpret_cast<PyObject*>(tv); PyLong_CheckExact(vo)) {
            int ov = 0; const long long t = PyLong_AsLongLongAndOverflow(vo, &ov);
            if (!ov) bv = static_cast<int64_t>(t);
        }
        if (bv >= 0 && bv <= 255) {
            auto* ba = reinterpret_cast<PyByteArrayObject*>(ba_o);
            const Py_ssize_t n = Py_SIZE(ba);
            if (ba->ob_exports == 0 && n + 1 < ba->ob_alloc) {
                ba->ob_start[n] = static_cast<char>(bv);
                ba->ob_start[n + 1] = '\0';
                Py_SET_SIZE(ba, n + 1);
                return 1;
            }
            if (PyByteArray_Resize(ba_o, n + 1) < 0) return 0;
            PyByteArray_AS_STRING(ba_o)[n] = static_cast<char>(bv);
            return 1;
        }
    }
#endif
    PyObject* vo = v16_rt_box_tagged(tv);
    if (!vo) return 0;
    PyObject* r = PyObject_CallMethod(ba_o, "append", "O", vo);
    Py_DECREF(vo);
    if (!r) return 0;
    Py_DECREF(r);
    return 1;
}

inline int64_t v16_rt_raise_slot_unbound(PyObject* obj, PyObject* name) noexcept {
    PyErr_Format(PyExc_AttributeError, "'%.100s' object has no attribute '%U'", Py_TYPE(obj)->tp_name, name);
    return 0;
}

inline PyObject* v16_rt_vectorcall(PyObject* fn, PyObject* const* args, int64_t nargs, PyObject* kwnames) noexcept {
    return PyObject_Vectorcall(fn, args, size_t(nargs), kwnames);
}
inline PyObject* v16_rt_super_attr(PyObject* super_cls, PyObject* tp, PyObject* self, PyObject* name) noexcept {
    PyObject* sa[2] = {tp, self};
    PyObject* sup = PyObject_Vectorcall(super_cls, sa, 2, nullptr);
    if (!sup) return nullptr;
    PyObject* out = PyObject_GetAttr(sup, name);
    Py_DECREF(sup);
    return out;
}
inline PyObject* v16_rt_build_list(PyObject* const* items, int64_t n) noexcept {
    PyObject* l = PyList_New(n); if (!l) return nullptr;
    for (int64_t i = 0; i < n; ++i) PyList_SET_ITEM(l, i, Py_NewRef(items[i]));
    return l;
}
inline PyObject* v16_rt_build_tuple(PyObject* const* items, int64_t n) noexcept {
    PyObject* t = PyTuple_New(n); if (!t) return nullptr;
    for (int64_t i = 0; i < n; ++i) PyTuple_SET_ITEM(t, i, Py_NewRef(items[i]));
    return t;
}
inline PyObject* v16_rt_build_map(PyObject* const* kv, int64_t npairs) noexcept {
    PyObject* d = _PyDict_NewPresized(npairs); if (!d) return nullptr;
    for (int64_t i = 0; i < npairs; ++i)
        if (PyDict_SetItem(d, kv[i * 2], kv[i * 2 + 1]) < 0) { Py_DECREF(d); return nullptr; }
    return d;
}
inline int64_t v16_rt_list_append(PyObject* l, PyObject* v) noexcept { return PyList_Append(l, v) == 0 ? 1 : 0; }
inline PyObject* v16_rt_build_slice(PyObject* start, PyObject* stop, PyObject* step) noexcept { return PySlice_New(start, stop, step); }
inline PyObject* v16_rt_binary_slice(PyObject* cont, PyObject* start, PyObject* stop) noexcept {
    PyObject* sl = PySlice_New(start == Py_None ? nullptr : start, stop == Py_None ? nullptr : stop, nullptr);
    if (!sl) return nullptr;
    PyObject* res = PyObject_GetItem(cont, sl);
    Py_DECREF(sl);
    return res;
}
inline int64_t v16_rt_store_slice(PyObject* cont, PyObject* start, PyObject* stop, PyObject* val) noexcept {
    PyObject* sl = PySlice_New(start == Py_None ? nullptr : start, stop == Py_None ? nullptr : stop, nullptr);
    if (!sl) return 0;
    int rc = PyObject_SetItem(cont, sl, val);
    Py_DECREF(sl);
    return rc == 0 ? 1 : 0;
}
inline PyObject* v16_rt_build_set(PyObject* const* items, int64_t n) noexcept {
    PyObject* s = PySet_New(nullptr); if (!s) return nullptr;
    for (int64_t i = 0; i < n; ++i) if (PySet_Add(s, items[i]) < 0) { Py_DECREF(s); return nullptr; }
    return s;
}
inline int64_t v16_rt_set_add(PyObject* s, PyObject* v) noexcept { return PySet_Add(s, v) == 0 ? 1 : 0; }
inline int64_t v16_rt_map_add(PyObject* d, PyObject* k, PyObject* v) noexcept { return PyDict_SetItem(d, k, v) == 0 ? 1 : 0; }
inline PyObject* v16_rt_load_global(PyObject* globals, PyObject* builtins, PyObject* name) noexcept {
    PyObject* v = PyDict_GetItemWithError(globals, name);
    if (v) return Py_NewRef(v);
    if (PyErr_Occurred()) return nullptr;
    if (builtins && PyDict_Check(builtins)) {
        v = PyDict_GetItemWithError(builtins, name);
        if (v) return Py_NewRef(v);
        if (PyErr_Occurred()) return nullptr;
    }
    PyErr_Format(PyExc_NameError, "name '%U' is not defined", name);
    return nullptr;
}
inline int64_t v16_rt_store_global(PyObject* globals, PyObject* name, PyObject* v) noexcept {
    return PyDict_SetItem(globals, name, v) == 0 ? 1 : 0;
}
inline PyObject* v16_rt_load_deref(PyObject* fn_obj, int64_t idx) noexcept {
    auto* fn = reinterpret_cast<PyFunctionObject*>(fn_obj);
    if (!fn->func_closure || idx >= PyTuple_GET_SIZE(fn->func_closure)) {
        PyErr_SetString(PyExc_UnboundLocalError, "closure cell missing"); return nullptr;
    }
    PyObject* cell = PyTuple_GET_ITEM(fn->func_closure, idx);
    PyObject* val = PyCell_GET(cell);
    if (!val) { PyErr_SetString(PyExc_UnboundLocalError, "free variable referenced before assignment"); return nullptr; }
    return Py_NewRef(val);
}

inline PyObject* v16_rt_alloc_heap_obj(PyTypeObject* tp) noexcept {
    PyObject* empty_tup = PyTuple_New(0);
    if (!empty_tup) return nullptr;
    PyObject* obj = PyBaseObject_Type.tp_new(tp, empty_tup, nullptr);
    Py_DECREF(empty_tup);
    return obj;
}

inline PyObject* v16_rt_pic_getattr(PyObject* obj, v16::AttrPicSite* site, PyObject** fallback_slot) noexcept {
#if !defined(Py_GIL_DISABLED)
    if (auto* ep = v16::rt::lookup_attr_pic_entry(site, Py_TYPE(obj), false)) {
        const char* base = reinterpret_cast<const char*>(obj);
        if (ep->kind == 1u) {
            if (__builtin_expect(*reinterpret_cast<const void* const*>(base + v16::abi::MANAGED_DICT_OFF) == nullptr &&
                                 *reinterpret_cast<const uint8_t*>(base + ep->valid_off) != 0u, 1)) {
                if (PyObject* v = *reinterpret_cast<PyObject* const*>(base + ep->byte_off); __builtin_expect(v != nullptr, 1))
                    return fallback_slot ? v : Py_NewRef(v);
            }
        } else if (ep->kind == 2u) {
            if (PyObject* v = *reinterpret_cast<PyObject* const*>(base + ep->byte_off); __builtin_expect(v != nullptr, 1))
                return fallback_slot ? v : Py_NewRef(v);
        } else if (ep->kind == 3u && ep->swar_shape) {
            bool miss = false;
            PyObject* v = v16::swar::read_slot_for_pic(obj, static_cast<const v16::swar::SwarShapeDescriptor*>(ep->swar_shape),
                                                        ep->slot_idx, fallback_slot, miss);
            if (!miss) return v;
        } else if (ep->recipe) {
            bool hit = false;
            if (PyObject* v = v16::ic::exec_getattr_recipe(*ep->recipe, obj, fallback_slot, hit); hit) return v;
        }
    }
#endif
    PyObject* owned = PyObject_GetAttr(obj, site->attr_name);
    if (!owned) return nullptr;
    if (fallback_slot) { PyObject* prev = *fallback_slot; *fallback_slot = owned; Py_XDECREF(prev); }
    return owned;
}

inline int64_t v16_rt_pic_setattr(PyObject* obj, v16::AttrPicSite* site, PyObject* val) noexcept {
#if !defined(Py_GIL_DISABLED)
    PyTypeObject* tp = Py_TYPE(obj);
    if (auto* ep = v16::rt::lookup_attr_pic_entry(site, tp, true); ep && __builtin_expect(ep->can_store != 0u, 1)) {
        if (ep->kind == 1u) {
            if (v16::core::store_inline_value_obj(obj, tp, ep->byte_off, ep->slot_idx, val)) return 1;
        } else if (ep->kind == 2u) {
            auto* sp = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(obj) + ep->byte_off);
            PyObject* old = *sp;
            Py_INCREF(val);
            *sp = val;
            Py_XDECREF(old);
            return 1;
        } else if (ep->kind == 3u && ep->swar_shape) {
            const int rc = v16::swar::write_slot_obj(obj, static_cast<const v16::swar::SwarShapeDescriptor*>(ep->swar_shape), ep->slot_idx, val);
            if (rc >= 0) return rc;
        }
    }
#endif
    return PyObject_SetAttr(obj, site->attr_name, val) == 0 ? 1 : 0;
}

inline int64_t v16_rt_pic_setattr_f64(PyObject* obj, v16::AttrPicSite* site, uint64_t fbits) noexcept {
    double d = 0.0;
    std::memcpy(&d, &fbits, 8);
    PyTypeObject* tp = Py_TYPE(obj);
#if !defined(Py_GIL_DISABLED)
    if (auto* ep = v16::rt::lookup_attr_pic_entry(site, tp, true); ep && __builtin_expect(ep->can_store != 0u, 1)) {
        if (ep->kind == 1u) {
            if (const int64_t r = v16::core::store_inline_value_f64(obj, tp, ep->byte_off, ep->slot_idx, d); r >= 0) return r;
        } else if (ep->kind == 2u) {
            return v16::rt::store_f64_slot_ptr(reinterpret_cast<PyObject**>(reinterpret_cast<char*>(obj) + ep->byte_off), d);
        } else if (ep->kind == 3u && ep->swar_shape) {
            if (const int rc = v16::swar::write_slot_f64(obj, static_cast<const v16::swar::SwarShapeDescriptor*>(ep->swar_shape), ep->slot_idx, d); rc >= 0) return rc;
        }
    }
#else
    const v16::swar::SwarShapeDescriptor* shape = nullptr;
    if (const int32_t slot = v16::rt::swar_unshadowed_slot(tp, site->attr_name, shape); slot >= 0) {
        if (const int rc = v16::swar::write_slot_f64(obj, shape, static_cast<uint16_t>(slot), d); rc >= 0) return rc;
    }
#endif
    PyObject* nf = PyFloat_FromDouble(d);
    if (!nf) return 0;
    const int rc = PyObject_SetAttr(obj, site->attr_name, nf);
    Py_DECREF(nf);
    return rc == 0 ? 1 : 0;
}

inline int64_t v16_rt_pic_setattr_i64(PyObject* obj, v16::AttrPicSite* site, int64_t ival) noexcept {
    PyTypeObject* tp = Py_TYPE(obj);
#if !defined(Py_GIL_DISABLED)
    if (auto* ep = v16::rt::lookup_attr_pic_entry(site, tp, true); ep && ep->can_store != 0u && ep->kind == 3u && ep->swar_shape) {
        if (const int rc = v16::swar::write_slot_i64(obj, static_cast<const v16::swar::SwarShapeDescriptor*>(ep->swar_shape), ep->slot_idx, ival); rc >= 0) return rc;
    }
#else
    const v16::swar::SwarShapeDescriptor* shape = nullptr;
    if (const int32_t slot = v16::rt::swar_unshadowed_slot(tp, site->attr_name, shape); slot >= 0) {
        if (const int rc = v16::swar::write_slot_i64(obj, shape, static_cast<uint16_t>(slot), ival); rc >= 0) return rc;
    }
#endif
    PyObject* ni = v16::rt::fast_box_small_i64(ival);
    if (!ni) return 0;
    const int64_t ok = v16_rt_pic_setattr(obj, site, ni);
    Py_DECREF(ni);
    return ok;
}

inline bool v16_rt_meth_pic_unshadowed(
    const v16::MethPicEntry& e, PyObject* self, PyTypeObject* tp, PyObject* meth_name) noexcept {
    if (__builtin_expect(e.shadow_mode == 1u, 0)) return true;
#if !defined(Py_GIL_DISABLED)
    if (__builtin_expect(e.shadow_mode == 2u, 1)) {
        const auto* sb = reinterpret_cast<const char*>(self);
        if (__builtin_expect(
                *reinterpret_cast<const void* const*>(sb + v16::abi::MANAGED_DICT_OFF) == nullptr, 1)) {
            const uint8_t dv_valid = *reinterpret_cast<const uint8_t*>(sb + e.valid_off);
            if (__builtin_expect(dv_valid != 0u, 1)) {
                // 0-attribute fast shortcut: empty PyDictValues cannot shadow any method!
                const uint8_t dv_size = *reinterpret_cast<const uint8_t*>(
                    sb + (e.valid_off - v16::abi::PYDICTV_VALID_OFF + v16::abi::PYDICTV_SIZE_OFF));
                if (__builtin_expect(dv_size == 0u, 0)) return true;
                const auto* tb = reinterpret_cast<const char*>(tp);
                if (__builtin_expect(
                        *reinterpret_cast<const void* const*>(tb + v16::abi::PYHEAPTYPE_CACHED_KEYS_OFF) ==
                            e.shadow_dk_ptr,
                        1)) {
                    if (e.shadow_match_idx >= 0) {
                        return *reinterpret_cast<const void* const*>(sb + e.shadow_val_off) == nullptr;
                    }
                    const auto* dkb = static_cast<const char*>(e.shadow_dk_ptr);
                    if (e.shadow_dk_ver != 0u &&
                        *reinterpret_cast<const uint32_t*>(dkb + e.shadow_dk_ver_off) == e.shadow_dk_ver) {
                        return true;
                    }
                    if (__builtin_expect(
                            *reinterpret_cast<const int64_t*>(dkb + e.shadow_nentries_off) == e.shadow_nentries,
                            1)) {
                        return true;
                    }
                }
            }
        }
    }
#endif
    if (e.shadow_mode == 3u && e.swar_shape) {
        return v16::swar::instance_slot_unshadowed(
            self, static_cast<const v16::swar::SwarShapeDescriptor*>(e.swar_shape),
            e.shadow_match_idx);
    }
    return v16::rt::instance_has_no_shadowing_attr(self, tp, meth_name);
}

inline PyObject* v16_rt_pic_vcmethod(
    v16::MethPicSite* site, PyObject* const* args, int64_t total_args, PyObject* kwnames) noexcept {
#if !defined(Py_GIL_DISABLED)
    PyObject* self = args[0];
    PyTypeObject* tp = Py_TYPE(self);
    const uint32_t ver = tp->tp_version_tag;
    if (__builtin_expect(ver != 0u, 1)) {
        PyTypeObject* const* tps = site->tps;
        for (int i = 0; i < static_cast<int>(v16::METH_PIC_WAY); ++i) {
            PyTypeObject* slot_tp = tps[i];
            if (slot_tp == nullptr) {
                if (!v16::ic::populate_meth_pic_entry(*site, i, tp)) break;
                auto& e = site->entries[i];
                if (e.fn != nullptr && v16_rt_meth_pic_unshadowed(e, self, tp, site->meth_name))
                    return e.fn->vectorcall(reinterpret_cast<PyObject*>(e.fn), args, size_t(total_args), kwnames);
                break;
            }
            if (slot_tp != tp) continue;
            auto& e = site->entries[i];
            if (__builtin_expect(e.tp_ver != ver, 0)) {
                v16::rt::clear_meth_pic_native(e);
                if (!v16::ic::populate_meth_pic_entry(*site, i, tp)) break;
            }
            if (__builtin_expect(e.fn != nullptr && v16_rt_meth_pic_unshadowed(e, self, tp, site->meth_name), 1)) {
                if (__builtin_expect(kwnames == nullptr, 1)) {
                    if (__builtin_expect(e.native_entry != nullptr, 1)) {
                        if (__builtin_expect(total_args == e.expected_nargs && e.unit_ptr && e.unit_ptr->is_valid() &&
                                             e.fn->func_code == e.unit_ptr->code_obj && e.fn->func_globals == e.unit_ptr->compiled_globals &&
                                             e.fn->func_builtins == e.unit_ptr->compiled_builtins, 1))
                            return v16::rt::exec_meth_pic_native(e, args, total_args, kwnames);
                        v16::rt::clear_meth_pic_native(e);
                    } else if (e.expected_nargs != -2) {
                        int32_t st = 0; v16::JitNativeEntryFn ne = nullptr;
                        std::shared_ptr<v16::CompiledPyUnit> uhold; vectorcallfunc orig_vc = nullptr;
                        if (v16::query_direct_jit_callee(e.fn, int32_t(total_args), ne, uhold, st, &orig_vc)) {
                            v16::rt::pic_retire_state().retire(e.unit_hold);
                            e.native_entry = ne; e.orig_vectorcall = orig_vc ? orig_vc : uhold->orig_vectorcall;
                            e.unit_ptr = uhold.get(); e.unit_hold = std::move(uhold); e.expected_nargs = int32_t(total_args);
                            return v16::rt::exec_meth_pic_native(e, args, total_args, kwnames);
                        } else if (st == -2) e.expected_nargs = -2;
                    }
                }
                return e.fn->vectorcall(reinterpret_cast<PyObject*>(e.fn), args, size_t(total_args), kwnames);
            }
            break;
        }
    }
#endif
    return PyObject_VectorcallMethod(site->meth_name, args, size_t(total_args) | PY_VECTORCALL_ARGUMENTS_OFFSET, kwnames);
}

inline PyObject* v16_rt_list_repeat_one(PyObject* item, int64_t n) noexcept {
    const Py_ssize_t sz = (n <= 0) ? 0 : Py_ssize_t(n);
    PyObject* lst = PyList_New(sz);
    if (!lst) return nullptr;
    if (sz > 0) {
        PyObject** dst = reinterpret_cast<PyListObject*>(lst)->ob_item;
#if !defined(Py_GIL_DISABLED) && !defined(Py_REF_DEBUG)
        if (!_Py_IsImmortal(item)) {
            const uint64_t cur = static_cast<uint64_t>(item->ob_refcnt);
            const uint64_t add = static_cast<uint64_t>(sz);
            if (add >= static_cast<uint64_t>(_Py_IMMORTAL_MINIMUM_REFCNT) ||
                cur + add >= static_cast<uint64_t>(_Py_IMMORTAL_MINIMUM_REFCNT)) {
                item->ob_refcnt = _Py_IMMORTAL_INITIAL_REFCNT;
            } else {
                item->ob_refcnt = static_cast<decltype(item->ob_refcnt)>(cur + add);
            }
        }
        std::fill_n(dst, sz, item);
#else
        for (Py_ssize_t i = 0; i < sz; ++i) dst[i] = Py_NewRef(item);
#endif
    }
    return lst;
}

inline PyObject* v16_rt_list_repeat_one_py(PyObject* item, PyObject* count_obj) noexcept {
    if (__builtin_expect(PyLong_CheckExact(count_obj), 1)) {
        int ov = 0;
        const long long n = PyLong_AsLongLongAndOverflow(count_obj, &ov);
        if (__builtin_expect(ov == 0, 1)) return v16_rt_list_repeat_one(item, static_cast<int64_t>(n));
    }
    PyObject* tmp = PyList_New(1);
    if (!tmp) return nullptr;
    PyList_SET_ITEM(tmp, 0, Py_NewRef(item));
    PyObject* res = PyNumber_Multiply(tmp, count_obj);
    Py_DECREF(tmp);
    return res;
}

inline int64_t v16_rt_isinstance(PyObject* inst, PyObject* cls) noexcept {
    if (PyType_CheckExact(cls)) {
        if (Py_TYPE(inst) == reinterpret_cast<PyTypeObject*>(cls)) return 1;
    }
    int r = PyObject_IsInstance(inst, cls);
    return (r < 0) ? -1 : int64_t(r);
}

inline const double* v16_rt_fetch_tile_f64(PyObject* obj, int64_t offset, int64_t count, double* dst) noexcept {
    if (offset < 0 || count < 0) return nullptr;
    if (PyList_CheckExact(obj)) {
        auto* lst = reinterpret_cast<PyListObject*>(obj);
        const Py_ssize_t n = Py_SIZE(lst);
        if (offset > n || count > n - offset) return nullptr;
        PyObject** items = lst->ob_item + offset;
        if (count > 0 && v16::substrate::host_simd_witness().select_reduction_kernels(size_t(count)).gather_typed_f64(
                             reinterpret_cast<void* const*>(items), offsetof(PyObject, ob_type),
                             reinterpret_cast<uintptr_t>(&PyFloat_Type), offsetof(PyFloatObject, ob_fval), dst, size_t(count))) {
            return dst;
        }
        for (int64_t i = 0; i < count; ++i) {
            PyObject* it = items[i];
            if (PyFloat_CheckExact(it)) dst[i] = PyFloat_AS_DOUBLE(it);
            else if (PyLong_CheckExact(it) && !PyBool_Check(it)) {
                double dv = PyLong_AsDouble(it);
                if (dv == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
                dst[i] = dv;
            } else return nullptr;
        }
        return dst;
    }
    Py_buffer v{};
    if (PyObject_GetBuffer(obj, &v, PyBUF_FORMAT | PyBUF_STRIDES) == 0) {
        size_t end_elems = 0, end_bytes = 0;
        const bool ok = v.buf && v.len >= 0 && v.itemsize == 8 && v.ndim == 1 && !v.suboffsets &&
                        (!v.strides || v.strides[0] == 8) && v.format && v.format[0] == 'd' && !v.format[1] &&
                        !__builtin_add_overflow(static_cast<size_t>(offset), static_cast<size_t>(count), &end_elems) &&
                        !__builtin_mul_overflow(end_elems, sizeof(double), &end_bytes) &&
                        end_bytes <= static_cast<size_t>(v.len);
        if (ok && count > 0) std::memcpy(dst, static_cast<const double*>(v.buf) + offset, static_cast<size_t>(count) * sizeof(double));
        PyBuffer_Release(&v);
        return ok ? dst : nullptr;
    }
    PyErr_Clear();
    return nullptr;
}

inline int64_t v16_rt_validate_obj_list(
    PyObject* list_obj, PyTypeObject* elem_tp,
    const int32_t* f64_offs, int64_t n_f64,
    const int32_t* i64_offs, int64_t n_i64) noexcept {
    if (!list_obj || !PyList_CheckExact(list_obj) || !elem_tp) return 0;
    const Py_ssize_t n = Py_SIZE(list_obj);
    PyObject** items = reinterpret_cast<PyListObject*>(list_obj)->ob_item;
    const bool inline_vals = (elem_tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) != 0;
#if defined(Py_GIL_DISABLED)
    if (inline_vals) return 0;
#endif
    const Py_ssize_t bsz = elem_tp->tp_basicsize;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* el = items[i];
        if (!el || Py_TYPE(el) != elem_tp) return 0;
        const char* base = reinterpret_cast<const char*>(el);
#if !defined(Py_GIL_DISABLED)
        if (inline_vals) {
            if (*reinterpret_cast<const void* const*>(base + v16::abi::MANAGED_DICT_OFF) != nullptr) return 0;
            uint8_t valid = *reinterpret_cast<const uint8_t*>(base + bsz + v16::abi::PYDICTV_VALID_OFF);
            if (!valid) return 0;
        }
#else
        (void)bsz;
#endif
        for (int64_t k = 0; k < n_f64; ++k) {
            PyObject* fv = *reinterpret_cast<PyObject* const*>(base + f64_offs[k]);
            if (!fv || !PyFloat_CheckExact(fv)) return 0;
        }
        for (int64_t k = 0; k < n_i64; ++k) {
            PyObject* iv = *reinterpret_cast<PyObject* const*>(base + i64_offs[k]);
            if (!iv || !PyLong_CheckExact(iv) || PyBool_Check(iv)) return 0;
            auto* lo = reinterpret_cast<PyLongObject*>(iv);
            if ((lo->long_value.lv_tag >> 3) > 2) {
                int ov = 0; (void)PyLong_AsLongLongAndOverflow(iv, &ov);
                if (ov) return 0;
            }
        }
    }
    return 1;
}

inline void v16_rt_raise_index_err() noexcept { PyErr_SetString(PyExc_IndexError, "list index out of range"); }
} // extern "C"

