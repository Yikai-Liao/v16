#pragma once

// ============================================================================
// Python 3.15+ Verified Layout Authority, PEP 649 Hints, PEP 659 IC & C-ABI
// ============================================================================

#define PY_SSIZE_T_CLEAN
#define Py_BUILD_CORE
#include "pyjit/flat_ssa.hpp"

#include <opcode_ids.h>
#include <structmember.h>
#include <internal/pycore_code.h>
#include <internal/pycore_dict.h>
#include <internal/pycore_long.h>
#include <internal/pycore_object.h>
#define NEED_OPCODE_METADATA
#include <internal/pycore_opcode_metadata.h>

#include "substrate/bedrock_hooks.hpp"
#include "substrate/tile_kernels.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace fulmen::pyjit::rt {

// Compile-time verified CPython 3.15+ layout invariants (zero silent drift!)
static_assert(PY_VERSION_HEX >= 0x030F0000, "Fulmen locks minimum Python version to 3.15+");
static_assert(offsetof(PyObject, ob_refcnt) == 0 && offsetof(PyObject, ob_type) == 8);
#if !defined(Py_GIL_DISABLED) && !PY_BIG_ENDIAN && SIZEOF_VOID_P == 8
static_assert(sizeof(reinterpret_cast<PyObject*>(0)->ob_refcnt) == 4 && _Py_IMMORTAL_MINIMUM_REFCNT == (1ULL << 31));
#endif
static_assert(offsetof(PyVarObject, ob_size) == 16 && offsetof(PyFloatObject, ob_fval) == 16);
static_assert(offsetof(PyLongObject, long_value.lv_tag) == 16 && offsetof(PyLongObject, long_value.ob_digit) == 24);
static_assert(offsetof(PyListObject, ob_item) == 24 && offsetof(PyTupleObject, ob_item) == 32);
static_assert(offsetof(PyDictValues, valid) == 3 && offsetof(PyDictValues, values) == 8);
static_assert(offsetof(PyTypeObject, tp_basicsize) == 32);

inline constexpr int32_t kTpVersionOff = int32_t(offsetof(PyTypeObject, tp_version_tag));

// Single-authority CPython 3.15+ wordcode decoder (`EXTENDED_ARG` + PEP 659 caches).
// `pc` is the logical start offset (including any `EXTENDED_ARG` prefix, matching all
// CPython jump targets); `cache_ptr` points immediately after the real opcode word;
// `npc` is the offset after inline cache words (base for relative jump offsets).
struct DecodedBc {
    Py_ssize_t pc = 0;
    Py_ssize_t npc = 0;
    uint8_t raw_op = 0;
    uint8_t base_op = 0;
    int arg = 0;
    const _Py_CODEUNIT* cache_ptr = nullptr;
    uint32_t py_line = 0;
};

template <typename Fn>
inline bool for_each_bytecode(PyCodeObject* co, Fn&& cb) {
    if (!co) return false;
    const _Py_CODEUNIT* bc = _PyCode_CODE(co);
    const Py_ssize_t len = Py_SIZE(co);
    Py_ssize_t prefix_pc = -1;
    uint32_t ext = 0;
    for (Py_ssize_t cur = 0; cur < len;) {
        const uint8_t rop = bc[cur].op.code;
        const uint8_t bop = _PyOpcode_Deopt[rop];
        if (bop == EXTENDED_ARG) {
            if (prefix_pc < 0) prefix_pc = cur;
            ext = (ext | uint32_t(bc[cur].op.arg)) << 8;
            ++cur;
            continue;
        }
        const Py_ssize_t logical_pc = (prefix_pc >= 0) ? prefix_pc : cur;
        const int full_arg = int(ext | uint32_t(bc[cur].op.arg));
        const Py_ssize_t next_pc = cur + 1 + _PyOpcode_Caches[bop];
        const int rln = PyCode_Addr2Line(co, int(cur * 2));
        DecodedBc ins{logical_pc, next_pc, rop, bop, full_arg, bc + cur + 1,
                      uint32_t(rln > 0 ? rln : co->co_firstlineno)};
        prefix_pc = -1;
        ext = 0;
        if (!cb(ins)) return false;
        cur = next_pc;
    }
    return true;
}

inline PyObject* get_common_const(int idx) noexcept {
    static PyObject* tbl[32] = {};
    static int count = -1;
    if (count < 0) {
        count = 0;
        if (PyObject* mod = PyImport_ImportModule("opcode")) {
            if (PyObject* lst = PyObject_GetAttrString(mod, "_common_constants")) {
                if (PySequence_Check(lst)) {
                    Py_ssize_t n = PySequence_Size(lst);
                    for (Py_ssize_t i = 0; i < n && i < 32; ++i) tbl[count++] = PySequence_GetItem(lst, i);
                }
                Py_DECREF(lst);
            }
            Py_DECREF(mod);
        }
        PyErr_Clear();
    }
    return (idx >= 0 && idx < count) ? tbl[idx] : nullptr;
}

inline PyObject* const* small_int_table() noexcept {
    static PyObject* tbl[257] = {};
    static bool ok = false;
    if (!ok) { for (int i = 0; i <= 256; ++i) tbl[i] = PyLong_FromLong(i); ok = true; }
    return tbl;
}

inline PyTypeObject* get_array_type() noexcept {
    static PyTypeObject* cached = nullptr;
    if (cached) return cached;
    PyObject* m = PyImport_GetModuleDict() ? PyDict_GetItemString(PyImport_GetModuleDict(), "array") : nullptr;
    PyObject* c = (m && PyModule_Check(m)) ? PyDict_GetItemString(PyModule_GetDict(m), "array") : nullptr;
    if (c && PyType_Check(c)) cached = reinterpret_cast<PyTypeObject*>(c);
    return cached;
}

// PEP 649 / 749 Lazy Annotation Reader (`annotationlib.Format.FORWARDREF = 3`)
inline PyObject* get_annotations_forwardref(PyObject* obj) noexcept {
    static PyObject* get_ann_fn = nullptr;
    static PyObject* fmt_fwd = nullptr;
    if (!get_ann_fn) {
        if (PyObject* mod = PyImport_ImportModule("annotationlib")) {
            get_ann_fn = PyObject_GetAttrString(mod, "get_annotations");
            fmt_fwd = PyLong_FromLong(3); // Format.FORWARDREF
            Py_DECREF(mod);
        }
        PyErr_Clear();
    }
    if (!get_ann_fn || !fmt_fwd) return nullptr;
    PyObject* args[2] = {obj, fmt_fwd};
    PyObject* kwn = Py_BuildValue("(s)", "format");
    PyObject* res = PyObject_Vectorcall(get_ann_fn, args, 1, kwn);
    Py_XDECREF(kwn);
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

inline IcAttrHint read_ic_attr(uint8_t rop, const _Py_CODEUNIT* cache_ptr) noexcept {
    if (!ic_contract_ok().load(std::memory_order_relaxed)) return {};
    if (rop != LOAD_ATTR_SLOT && rop != STORE_ATTR_SLOT && rop != LOAD_ATTR_INSTANCE_VALUE && rop != STORE_ATTR_INSTANCE_VALUE)
        return {};
    const auto* ac = reinterpret_cast<const _PyAttrCache*>(cache_ptr);
    uint32_t ver = 0; std::memcpy(&ver, ac->version, 4);
    if (ver == 0) return {};
    bool slot = (rop == LOAD_ATTR_SLOT || rop == STORE_ATTR_SLOT);
    return {true, slot, ver, int32_t(ac->index)};
}

inline IcMethHint read_ic_method(uint8_t rop, const _Py_CODEUNIT* cache_ptr) noexcept {
    if (!ic_contract_ok().load(std::memory_order_relaxed)) return {};
    if (rop != LOAD_ATTR_METHOD_WITH_VALUES && rop != LOAD_ATTR_METHOD_NO_DICT && rop != LOAD_ATTR_METHOD_LAZY_DICT)
        return {};
    const auto* mc = reinterpret_cast<const _PyLoadMethodCache*>(cache_ptr);
    uint32_t ver = 0; std::memcpy(&ver, mc->type_version, 4);
    PyObject* descr = nullptr; std::memcpy(&descr, mc->descr, sizeof(PyObject*));
    if (ver == 0 || !descr || !PyFunction_Check(descr)) return {};
    return {true, ver, reinterpret_cast<PyFunctionObject*>(descr)};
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
        _Py_CODEUNIT* bc = _PyCode_CODE(co);
        for (Py_ssize_t pc = 0; pc < Py_SIZE(co) && ok;) {
            const uint8_t rop = bc[pc].op.code;
            const uint8_t b = _PyOpcode_Deopt[rop];
            if (rop == LOAD_ATTR_INSTANCE_VALUE) {
                IcAttrHint h = read_ic_attr(rop, &bc[pc + 1]);
                const int32_t exp_off = int32_t(Py_TYPE(pi)->tp_basicsize + offsetof(PyDictValues, values) + 1 * sizeof(PyObject*));
                PyObject* actual = h.valid ? *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(pi) + h.byte_offset) : nullptr;
                if (!h.valid || h.is_slot || h.tp_ver != Py_TYPE(pi)->tp_version_tag || h.byte_offset != exp_off || actual != exp_ib) {
                    ok = false; out_detail = "LOAD_ATTR_INSTANCE_VALUE_DRIFT";
                } else saw_inline = true;
            } else if (rop == LOAD_ATTR_SLOT) {
                IcAttrHint h = read_ic_attr(rop, &bc[pc + 1]);
                PyObject* actual = h.valid ? *reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(ps) + h.byte_offset) : nullptr;
                if (!h.valid || !h.is_slot || h.tp_ver != Py_TYPE(ps)->tp_version_tag || h.byte_offset < 16 || actual != exp_sb) {
                    ok = false; out_detail = "LOAD_ATTR_SLOT_DRIFT";
                } else saw_slot = true;
            } else if (rop == LOAD_ATTR_METHOD_WITH_VALUES) {
                IcMethHint m = read_ic_method(rop, &bc[pc + 1]);
                if (!m.valid || m.tp_ver != Py_TYPE(pi)->tp_version_tag || !m.fn) {
                    ok = false; out_detail = "LOAD_ATTR_METHOD_DRIFT";
                } else saw_meth = true;
            }
            pc += 1 + _PyOpcode_Caches[b];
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

// Thread-local LIFO Borrowed-Ref Nursery for branch-merged / complex PyObj expressions
struct TlsRefPool {
    std::vector<PyObject*> refs;
    uint64_t enter() noexcept { return uint64_t(refs.size()); }
    PyObject* keep(PyObject* o) noexcept { if (o) refs.push_back(o); return o; }
    void leave(uint64_t m) noexcept {
        while (refs.size() > size_t(m)) { PyObject* o = refs.back(); refs.pop_back(); Py_DECREF(o); }
    }
};
inline TlsRefPool& tls_refs() noexcept { thread_local TlsRefPool p; return p; }
inline int64_t& tls_rec_depth() noexcept { thread_local int64_t d = 0; return d; }

} // namespace fulmen::pyjit::rt

// ============================================================================
// Orthogonal C-ABI Runtime Primitives Called by Native Unified64 Code
// ============================================================================
extern "C" {

inline uint64_t  fulmen_rt_ref_enter() noexcept { return fulmen::pyjit::rt::tls_refs().enter(); }
inline PyObject* fulmen_rt_ref_keep(PyObject* o) noexcept { return fulmen::pyjit::rt::tls_refs().keep(o); }
inline int64_t   fulmen_rt_ref_leave(uint64_t m) noexcept { fulmen::pyjit::rt::tls_refs().leave(m); return 0; }
inline int64_t   fulmen_rt_rec_enter() noexcept { int64_t& d = fulmen::pyjit::rt::tls_rec_depth(); if (d >= 900) return 0; ++d; return 1; }
inline int64_t   fulmen_rt_rec_leave() noexcept { --fulmen::pyjit::rt::tls_rec_depth(); return 0; }

inline int64_t fulmen_rt_store_pyslot(PyObject** slot, PyObject* val) noexcept {
    Py_XINCREF(val);
    PyObject* old = *slot;
    *slot = val;
    Py_XDECREF(old);
    return 0;
}
inline int64_t fulmen_rt_move_pyslot(PyObject** slot, PyObject* owned_val) noexcept {
    PyObject* old = *slot;
    *slot = owned_val;
    Py_XDECREF(old);
    return 0;
}
inline int64_t fulmen_rt_unpack_seq(PyObject* seq, PyObject** out, int64_t expected_n) noexcept {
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
    for (int64_t i = 0; i < expected_n; ++i) {
        PyObject* item = PyIter_Next(it);
        if (!item) {
            if (!PyErr_Occurred())
                PyErr_Format(PyExc_ValueError, "not enough values to unpack (expected %lld, got %lld)",
                             (long long)expected_n, (long long)i);
            for (int64_t k = 0; k < i; ++k) Py_DECREF(out[k]);
            Py_DECREF(it);
            return 0;
        }
        out[i] = item;
    }
    PyObject* extra = PyIter_Next(it);
    Py_DECREF(it);
    if (extra) {
        Py_DECREF(extra);
        for (int64_t k = 0; k < expected_n; ++k) Py_DECREF(out[k]);
        PyErr_Format(PyExc_ValueError, "too many values to unpack (expected %lld)", (long long)expected_n);
        return 0;
    }
    if (PyErr_Occurred()) {
        for (int64_t k = 0; k < expected_n; ++k) Py_DECREF(out[k]);
        return 0;
    }
    return 1;
}
inline int64_t fulmen_rt_clear_pyslots(PyObject** slots, int64_t n) noexcept {
    for (int64_t i = 0; i < n; ++i) { Py_XDECREF(slots[i]); slots[i] = nullptr; }
    return 0;
}
inline PyObject* fulmen_rt_get_iter(PyObject* seq) noexcept { return PyObject_GetIter(seq); }
inline PyObject* fulmen_rt_iter_next(PyObject* it) noexcept {
    PyObject* nxt = (*Py_TYPE(it)->tp_iternext)(it);
    if (nxt) return nxt;
    if (PyErr_Occurred()) {
        if (PyErr_ExceptionMatches(PyExc_StopIteration)) { PyErr_Clear(); return reinterpret_cast<PyObject*>(uintptr_t(1)); }
        return nullptr;
    }
    return reinterpret_cast<PyObject*>(uintptr_t(1));
}

inline int64_t fulmen_rt_unbox_i64_slow(PyObject* o, int64_t* ok) noexcept {
    int ovf = 0; long long v = PyLong_AsLongLongAndOverflow(o, &ovf);
    if (ovf || (v == -1 && PyErr_Occurred())) { PyErr_Clear(); *ok = 0; return 0; }
    *ok = 1; return int64_t(v);
}
inline PyObject* fulmen_rt_box_i64(int64_t v) noexcept { return PyLong_FromLongLong(v); }
inline PyObject* fulmen_rt_box_bool(int64_t b) noexcept { return Py_NewRef(b ? Py_True : Py_False); }
inline PyObject* fulmen_rt_incref(PyObject* o) noexcept { Py_XINCREF(o); return o; }
inline int64_t   fulmen_rt_decref(PyObject* o) noexcept { Py_XDECREF(o); return 0; }

inline int64_t fulmen_rt_floordiv_i64(int64_t a, int64_t b) noexcept { int64_t q = a / b, r = a % b; if (r && ((r ^ b) < 0)) --q; return q; }
inline int64_t fulmen_rt_mod_i64(int64_t a, int64_t b) noexcept { int64_t r = a % b; if (r && ((r ^ b) < 0)) r += b; return r; }

inline int64_t fulmen_rt_raise_exc(PyObject* exc) noexcept {
    if (!exc) PyErr_SetString(PyExc_RuntimeError, "Fulmen raised error");
    else if (PyExceptionInstance_Check(exc)) PyErr_SetObject(PyObject_Type(exc), exc);
    else if (PyExceptionClass_Check(exc)) PyErr_SetNone(exc);
    else PyErr_SetObject(PyExc_Exception, exc);
    return 0;
}

inline int64_t fulmen_rt_list_store_f64_slow(PyObject* lo, int64_t idx, uint64_t bits) noexcept {
    double d = 0.0; std::memcpy(&d, &bits, 8);
    PyObject* nf = PyFloat_FromDouble(d); if (!nf) return 0;
    auto* lst = reinterpret_cast<PyListObject*>(lo);
    PyObject* old = lst->ob_item[idx]; lst->ob_item[idx] = nf; Py_DECREF(old);
    return 1;
}
inline int64_t fulmen_rt_slot_store_f64_slow(PyObject* o, int64_t off, uint64_t bits) noexcept {
    double d = 0.0; std::memcpy(&d, &bits, 8);
    PyObject* nf = PyFloat_FromDouble(d); if (!nf) return 0;
    auto* sl = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(o) + off);
    PyObject* old = *sl; *sl = nf; Py_XDECREF(old);
    return 1;
}
inline int64_t fulmen_rt_slot_store_i64_slow(PyObject* o, int64_t off, int64_t val) noexcept {
    PyObject* ni = PyLong_FromLongLong(val); if (!ni) return 0;
    auto* sl = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(o) + off);
    PyObject* old = *sl; *sl = ni; Py_XDECREF(old);
    return 1;
}

inline PyObject* fulmen_rt_getattr(PyObject* o, PyObject* name) noexcept { return PyObject_GetAttr(o, name); }
inline int64_t   fulmen_rt_setattr(PyObject* o, PyObject* name, PyObject* v) noexcept { return PyObject_SetAttr(o, name, v) == 0 ? 1 : 0; }
inline PyObject* fulmen_rt_subscr(PyObject* c, PyObject* k) noexcept {
    if (PyDict_CheckExact(c)) {
        PyObject* r = PyDict_GetItemWithError(c, k);
        if (r) return Py_NewRef(r);
        if (PyErr_Occurred()) return nullptr;
    }
    return PyObject_GetItem(c, k);
}
inline int64_t fulmen_rt_store_subscr(PyObject* c, PyObject* k, PyObject* v) noexcept {
    if (PyDict_CheckExact(c)) return PyDict_SetItem(c, k, v) == 0 ? 1 : 0;
    return PyObject_SetItem(c, k, v) == 0 ? 1 : 0;
}

inline PyObject* fulmen_rt_binop(int64_t op, PyObject* a, PyObject* b) noexcept {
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
        case 26: return fulmen_rt_subscr(a, b);
        default: PyErr_SetString(PyExc_SystemError, "unknown binop"); return nullptr;
    }
}

inline int64_t fulmen_rt_richcmp(PyObject* a, PyObject* b, int64_t op) noexcept {
    PyObject* res = PyObject_RichCompare(a, b, int(op));
    if (!res) return -1;
    int t = PyObject_IsTrue(res);
    Py_DECREF(res);
    return (t < 0) ? -1 : int64_t(t);
}
inline PyObject* fulmen_rt_richcmp_obj(PyObject* a, PyObject* b, int64_t op) noexcept {
    return PyObject_RichCompare(a, b, int(op));
}
inline PyObject* fulmen_rt_f64_to_int(double x) noexcept {
    return PyLong_FromDouble(x);
}
inline int64_t fulmen_rt_raise_div0() noexcept {
    PyErr_SetString(PyExc_ZeroDivisionError, "division by zero");
    return 0;
}
inline int64_t fulmen_rt_raise_neg_shift() noexcept {
    PyErr_SetString(PyExc_ValueError, "negative shift count");
    return 0;
}
inline int64_t fulmen_rt_raise_math_domain() noexcept {
    PyErr_SetString(PyExc_ValueError, "math domain error");
    return 0;
}
inline int64_t fulmen_rt_raise_unbound(PyObject* name) noexcept {
    PyErr_Format(PyExc_UnboundLocalError, "cannot access local variable '%U' where it is not associated with a value", name);
    return 0;
}
inline int64_t fulmen_rt_contains(PyObject* seq, PyObject* item, int64_t invert) noexcept {
    int r = PySequence_Contains(seq, item);
    if (r < 0) return -1;
    return int64_t(invert ? !r : r);
}
inline int64_t fulmen_rt_truthy(PyObject* o) noexcept {
    if (o == Py_True) return 1;
    if (o == Py_False || o == Py_None) return 0;
    int r = PyObject_IsTrue(o);
    return (r < 0) ? -1 : int64_t(r);
}

inline PyObject* fulmen_rt_vectorcall(PyObject* fn, PyObject* const* args, int64_t nargs, PyObject* kwnames) noexcept {
    return PyObject_Vectorcall(fn, args, size_t(nargs), kwnames);
}
inline PyObject* fulmen_rt_vcmethod(PyObject* name, PyObject* const* args, int64_t total_args, PyObject* kwnames) noexcept {
    return PyObject_VectorcallMethod(name, args, size_t(total_args) | PY_VECTORCALL_ARGUMENTS_OFFSET, kwnames);
}
inline PyObject* fulmen_rt_super_attr(PyObject* super_cls, PyObject* tp, PyObject* self, PyObject* name) noexcept {
    PyObject* sa[2] = {tp, self};
    PyObject* sup = PyObject_Vectorcall(super_cls, sa, 2, nullptr);
    if (!sup) return nullptr;
    PyObject* out = PyObject_GetAttr(sup, name);
    Py_DECREF(sup);
    return out;
}
inline PyObject* fulmen_rt_build_list(PyObject* const* items, int64_t n) noexcept {
    PyObject* l = PyList_New(n); if (!l) return nullptr;
    for (int64_t i = 0; i < n; ++i) PyList_SET_ITEM(l, i, Py_NewRef(items[i]));
    return l;
}
inline PyObject* fulmen_rt_build_tuple(PyObject* const* items, int64_t n) noexcept {
    PyObject* t = PyTuple_New(n); if (!t) return nullptr;
    for (int64_t i = 0; i < n; ++i) PyTuple_SET_ITEM(t, i, Py_NewRef(items[i]));
    return t;
}
inline PyObject* fulmen_rt_build_map(PyObject* const* kv, int64_t npairs) noexcept {
    PyObject* d = _PyDict_NewPresized(npairs); if (!d) return nullptr;
    for (int64_t i = 0; i < npairs; ++i)
        if (PyDict_SetItem(d, kv[i * 2], kv[i * 2 + 1]) < 0) { Py_DECREF(d); return nullptr; }
    return d;
}
inline int64_t fulmen_rt_list_append(PyObject* l, PyObject* v) noexcept { return PyList_Append(l, v) == 0 ? 1 : 0; }
inline PyObject* fulmen_rt_build_slice(PyObject* start, PyObject* stop, PyObject* step) noexcept { return PySlice_New(start, stop, step); }
inline PyObject* fulmen_rt_binary_slice(PyObject* cont, PyObject* start, PyObject* stop) noexcept {
    PyObject* sl = PySlice_New(start == Py_None ? nullptr : start, stop == Py_None ? nullptr : stop, nullptr);
    if (!sl) return nullptr;
    PyObject* res = PyObject_GetItem(cont, sl);
    Py_DECREF(sl);
    return res;
}
inline int64_t fulmen_rt_store_slice(PyObject* cont, PyObject* start, PyObject* stop, PyObject* val) noexcept {
    PyObject* sl = PySlice_New(start == Py_None ? nullptr : start, stop == Py_None ? nullptr : stop, nullptr);
    if (!sl) return 0;
    int rc = PyObject_SetItem(cont, sl, val);
    Py_DECREF(sl);
    return rc == 0 ? 1 : 0;
}
inline PyObject* fulmen_rt_build_set(PyObject* const* items, int64_t n) noexcept {
    PyObject* s = PySet_New(nullptr); if (!s) return nullptr;
    for (int64_t i = 0; i < n; ++i) if (PySet_Add(s, items[i]) < 0) { Py_DECREF(s); return nullptr; }
    return s;
}
inline int64_t fulmen_rt_set_add(PyObject* s, PyObject* v) noexcept { return PySet_Add(s, v) == 0 ? 1 : 0; }
inline int64_t fulmen_rt_map_add(PyObject* d, PyObject* k, PyObject* v) noexcept { return PyDict_SetItem(d, k, v) == 0 ? 1 : 0; }
inline PyObject* fulmen_rt_load_global(PyObject* globals, PyObject* builtins, PyObject* name) noexcept {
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
inline int64_t fulmen_rt_store_global(PyObject* globals, PyObject* name, PyObject* v) noexcept {
    return PyDict_SetItem(globals, name, v) == 0 ? 1 : 0;
}
inline PyObject* fulmen_rt_load_deref(PyObject* fn_obj, int64_t idx) noexcept {
    auto* fn = reinterpret_cast<PyFunctionObject*>(fn_obj);
    if (!fn->func_closure || idx >= PyTuple_GET_SIZE(fn->func_closure)) {
        PyErr_SetString(PyExc_UnboundLocalError, "closure cell missing"); return nullptr;
    }
    PyObject* cell = PyTuple_GET_ITEM(fn->func_closure, idx);
    PyObject* val = PyCell_GET(cell);
    if (!val) { PyErr_SetString(PyExc_UnboundLocalError, "free variable referenced before assignment"); return nullptr; }
    return Py_NewRef(val);
}

inline PyObject* fulmen_rt_new_heap_instance(PyTypeObject* tp, PyObject* const* names, PyObject* const* fields, int64_t k) noexcept {
    static PyObject* empty_tup = nullptr;
    if (!empty_tup) empty_tup = PyTuple_New(0);
    PyObject* obj = PyBaseObject_Type.tp_new(tp, empty_tup, nullptr);
    if (!obj) return nullptr;
    for (int64_t i = 0; i < k; ++i) {
        if (PyObject_SetAttr(obj, names[i], fields[i]) < 0) {
            Py_DECREF(obj);
            return nullptr;
        }
    }
    return obj;
}

inline double* fulmen_rt_unbox_num_list_f64(PyObject* lo, int64_t* out_len) noexcept {
    if (!PyList_CheckExact(lo)) return nullptr;
    auto* lst = reinterpret_cast<PyListObject*>(lo);
    const int64_t n = Py_SIZE(lst); *out_len = n;
    auto* buf = static_cast<double*>(fulmen::substrate::fulmen_local_alloc(size_t(n ? n : 1) * 8u));
    if (!buf) return nullptr;
    // Fast Highway batch check & gather when all elements are exact PyFloat!
    if (n > 0 && fulmen::substrate::tile_kernels().gather_pyfloat_f64(
                     reinterpret_cast<void* const*>(lst->ob_item),
                     reinterpret_cast<uintptr_t>(&PyFloat_Type), buf, size_t(n))) {
        return buf;
    }
    for (int64_t i = 0; i < n; ++i) {
        PyObject* it = lst->ob_item[i];
        if (PyFloat_CheckExact(it)) buf[i] = PyFloat_AS_DOUBLE(it);
        else if (PyLong_CheckExact(it)) {
            double dv = PyLong_AsDouble(it);
            if (dv == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return nullptr; }
            buf[i] = dv;
        } else return nullptr;
    }
    return buf;
}

inline int64_t* fulmen_rt_unbox_list_i64(PyObject* lo, int64_t* out_len) noexcept {
    if (!PyList_CheckExact(lo)) return nullptr;
    auto* lst = reinterpret_cast<PyListObject*>(lo);
    const int64_t n = Py_SIZE(lst); *out_len = n;
    auto* buf = static_cast<int64_t*>(fulmen::substrate::fulmen_local_alloc(size_t(n ? n : 1) * 8u));
    if (!buf) return nullptr;
    for (int64_t i = 0; i < n; ++i) {
        PyObject* it = lst->ob_item[i];
        if (!PyLong_CheckExact(it) || PyBool_Check(it)) return nullptr;
        int ovf = 0; long long v = PyLong_AsLongLongAndOverflow(it, &ovf);
        if (ovf) return nullptr;
        buf[i] = int64_t(v);
    }
    return buf;
}

inline PyObject* fulmen_rt_box_f64_list(const double* buf, int64_t n) noexcept {
    PyObject* out = PyList_New(n); if (!out) return nullptr;
    for (int64_t i = 0; i < n; ++i) {
        PyObject* f = PyFloat_FromDouble(buf[i]);
        if (!f) { Py_DECREF(out); return nullptr; }
        PyList_SET_ITEM(out, i, f);
    }
    return out;
}

// L1-Tiled (`kL1TileElems = 1024` = 8 KiB) sequence length & tile-fetch authority
// Works uniformly across `list[float]`, `memoryview('d')`, `array('d')`, and 1D `float64` buffers
inline int64_t fulmen_rt_seq_len_f64(PyObject* obj) noexcept {
    if (PyList_CheckExact(obj)) return Py_SIZE(obj);
    if (PyMemoryView_Check(obj)) {
        const Py_buffer* v = PyMemoryView_GET_BUFFER(obj);
        if (v->buf && v->itemsize == 8 && v->ndim <= 1 &&
            (!v->strides || v->strides[0] == 8) && v->format && v->format[0] == 'd' && v->format[1] == '\0')
            return int64_t(v->len / 8);
        return -1;
    }
    if (PyObject_CheckBuffer(obj)) {
        Py_buffer v{};
        if (PyObject_GetBuffer(obj, &v, PyBUF_FORMAT | PyBUF_STRIDES) == 0) {
            bool ok = v.buf && v.itemsize == 8 && v.ndim == 1 &&
                      (!v.strides || v.strides[0] == 8) && v.format && v.format[0] == 'd' && v.format[1] == '\0';
            int64_t n = ok ? int64_t(v.len / 8) : -1;
            PyBuffer_Release(&v);
            return n;
        }
        PyErr_Clear();
    }
    return -1;
}

inline const double* fulmen_rt_fetch_tile_f64(PyObject* obj, int64_t offset, int64_t count, double* dst) noexcept {
    if (PyList_CheckExact(obj)) {
        auto* lst = reinterpret_cast<PyListObject*>(obj);
        if (offset < 0 || offset + count > Py_SIZE(lst)) return nullptr;
        PyObject** items = lst->ob_item + offset;
        if (count > 0 && fulmen::substrate::tile_kernels().gather_pyfloat_f64(
                             reinterpret_cast<void* const*>(items),
                             reinterpret_cast<uintptr_t>(&PyFloat_Type), dst, size_t(count))) {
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
    if (PyMemoryView_Check(obj)) {
        const Py_buffer* v = PyMemoryView_GET_BUFFER(obj);
        return static_cast<const double*>(v->buf) + offset;
    }
    Py_buffer v{};
    if (PyObject_GetBuffer(obj, &v, PyBUF_SIMPLE) == 0) {
        if (count > 0) std::memcpy(dst, static_cast<const double*>(v.buf) + offset, size_t(count) * sizeof(double));
        PyBuffer_Release(&v);
        return dst;
    }
    PyErr_Clear();
    return nullptr;
}

inline PyObject* fulmen_rt_alloc_list_uninit(int64_t n) noexcept { return PyList_New(n); }

inline int64_t fulmen_rt_scatter_tile_f64(PyObject* list_obj, int64_t offset, const double* src, int64_t count) noexcept {
    auto* lst = reinterpret_cast<PyListObject*>(list_obj);
    for (int64_t i = 0; i < count; ++i) {
        PyObject* f = PyFloat_FromDouble(src[i]);
        if (!f) return 0;
        PyObject* old = lst->ob_item[offset + i];
        lst->ob_item[offset + i] = f;
        Py_XDECREF(old);
    }
    return 1;
}

} // extern "C"
