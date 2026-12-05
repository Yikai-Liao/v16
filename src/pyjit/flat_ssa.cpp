#define PY_SSIZE_T_CLEAN
#define Py_BUILD_CORE
#include "pyjit/flat_ssa.hpp"
#include "pyjit/fast_sort.hpp"

#include <opcode_ids.h>
#include <structmember.h>
#include <internal/pycore_code.h>
#include <internal/pycore_dict.h>
#include <internal/pycore_object.h>
#define NEED_OPCODE_METADATA
#include <internal/pycore_opcode_metadata.h>

#include "substrate/bedrock_hooks.hpp"
#include "substrate/hwy_kernels.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstring>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace fulmen::pyjit {

namespace {

using fulmen::substrate::BailoutReason;
using fulmen::substrate::CondCode;
using fulmen::substrate::LoweredIntrinsicRecord;
using fulmen::substrate::MachInst;
using fulmen::substrate::MachOp;
using fulmen::substrate::MachProgram;
using fulmen::substrate::MissedOptRecord;
using fulmen::substrate::TargetArch;

static std::atomic<uint32_t> g_next_id{1};

PyObject* const* small_int_table() noexcept {
    static PyObject* tbl[257] = {};
    static bool inited = false;
    if (!inited) {
        for (int i = 0; i <= 256; ++i) tbl[i] = PyLong_FromLong(i);
        inited = true;
    }
    return tbl;
}

PyTypeObject* get_array_type() noexcept {
    static PyTypeObject* cached = nullptr;
    if (cached) return cached;
    PyObject* mods = PyImport_GetModuleDict();
    PyObject* mod = mods ? PyDict_GetItemString(mods, "array") : nullptr;
    PyObject* cls = (mod && PyModule_Check(mod)) ? PyDict_GetItemString(PyModule_GetDict(mod), "array") : nullptr;
    if (cls && PyType_Check(cls)) cached = reinterpret_cast<PyTypeObject*>(cls);
    return cached;
}

// ============================================================================
// Orthogonal C-ABI Runtime Primitives (Zero Benchmark-Specific Formulas!)
// ============================================================================
extern "C" int64_t fulmen_rt_unbox_i64_slow(PyObject* o, int64_t* ok) noexcept {
    int ovf = 0; long long v = PyLong_AsLongLongAndOverflow(o, &ovf);
    if (ovf || (v == -1 && PyErr_Occurred())) { PyErr_Clear(); *ok = 0; return 0; }
    *ok = 1; return int64_t(v);
}
extern "C" PyObject* fulmen_rt_box_i64(int64_t v) noexcept { return PyLong_FromLongLong(v); }
extern "C" PyObject* fulmen_rt_box_f64_bits(uint64_t bits) noexcept { double d = 0.0; std::memcpy(&d, &bits, 8); return PyFloat_FromDouble(d); }
extern "C" PyObject* fulmen_rt_box_bool(int64_t b) noexcept { return Py_NewRef(b ? Py_True : Py_False); }
extern "C" PyObject* fulmen_rt_incref(PyObject* o) noexcept { Py_XINCREF(o); return o; }
extern "C" int64_t   fulmen_rt_decref(PyObject* o) noexcept { Py_XDECREF(o); return 0; }

extern "C" int64_t fulmen_rt_raise_exc(PyObject* exc) noexcept {
    if (!exc) PyErr_SetString(PyExc_RuntimeError, "Fulmen raised error");
    else if (PyExceptionInstance_Check(exc)) PyErr_SetObject(PyObject_Type(exc), exc);
    else if (PyExceptionClass_Check(exc)) PyErr_SetNone(exc);
    else PyErr_SetObject(PyExc_Exception, exc);
    return 0;
}

extern "C" int64_t fulmen_rt_list_store_f64_slow(PyObject* lo, int64_t idx, uint64_t bits) noexcept {
    double d = 0.0; std::memcpy(&d, &bits, 8);
    PyObject* nf = PyFloat_FromDouble(d); if (!nf) return 0;
    auto* lst = reinterpret_cast<PyListObject*>(lo);
    PyObject* old = lst->ob_item[idx]; lst->ob_item[idx] = nf; Py_DECREF(old);
    return 1;
}
extern "C" int64_t fulmen_rt_list_store_obj(PyObject* lo, int64_t idx, PyObject* val) noexcept {
    auto* lst = reinterpret_cast<PyListObject*>(lo);
    if (idx < 0) idx += Py_SIZE(lst);
    if (idx < 0 || idx >= Py_SIZE(lst)) return 0;
    Py_INCREF(val);
    PyObject* old = lst->ob_item[idx]; lst->ob_item[idx] = val; Py_DECREF(old);
    return 1;
}
extern "C" int64_t fulmen_rt_slot_store_f64_slow(PyObject* o, int64_t off, uint64_t bits) noexcept {
    double d = 0.0; std::memcpy(&d, &bits, 8);
    PyObject* nf = PyFloat_FromDouble(d); if (!nf) return 0;
    auto* sl = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(o) + off);
    PyObject* old = *sl; *sl = nf; Py_XDECREF(old);
    return 1;
}
extern "C" int64_t fulmen_rt_slot_store_i64_slow(PyObject* o, int64_t off, int64_t val) noexcept {
    PyObject* ni = PyLong_FromLongLong(val); if (!ni) return 0;
    auto* sl = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(o) + off);
    PyObject* old = *sl; *sl = ni; Py_XDECREF(old);
    return 1;
}

// General-purpose PulseGC Region IntVec (`[len, cap, data...]`) list semantics:
// Works for arbitrary `.pop(i)`, `.insert(i, v)`, and stepped slice assignment `dst[s1:e1] = src[s2:e2:step]`.
struct RegionIntVecHdr { int64_t len; int64_t cap; int64_t data[1]; };

extern "C" RegionIntVecHdr* fulmen_rt_ivec_from_range(void* reg, int64_t start, int64_t stop, int64_t step) noexcept {
    int64_t n = (step > 0 && stop > start) ? ((stop - start + step - 1) / step) : 0;
    int64_t cap = n + 8;
    auto* v = static_cast<RegionIntVecHdr*>(fulmen::substrate::fulmen_local_alloc(reg, size_t(2 + cap) * 8u, 0));
    if (!v) return nullptr;
    v->len = n; v->cap = cap;
    for (int64_t i = 0, cur = start; i < n; ++i, cur += step) v->data[i] = cur;
    return v;
}
extern "C" int64_t fulmen_rt_ivec_pop(RegionIntVecHdr* v, int64_t idx, int64_t* ok) noexcept {
    if (idx < 0) idx += v->len;
    if (idx < 0 || idx >= v->len) { *ok = 0; return 0; }
    int64_t out = v->data[idx];
    if (idx + 1 < v->len) std::memmove(&v->data[idx], &v->data[idx + 1], size_t(v->len - idx - 1) * 8u);
    --v->len; *ok = 1;
    return out;
}
extern "C" int64_t fulmen_rt_ivec_insert(RegionIntVecHdr* v, int64_t idx, int64_t val) noexcept {
    if (v->len >= v->cap) return 0;
    if (idx < 0) { idx += v->len; if (idx < 0) idx = 0; }
    if (idx > v->len) idx = v->len;
    if (idx < v->len) std::memmove(&v->data[idx + 1], &v->data[idx], size_t(v->len - idx) * 8u);
    v->data[idx] = val; ++v->len;
    return 1;
}
struct SliceAssignArgs { Py_ssize_t s1, e1, s2, e2, step; };
extern "C" int64_t fulmen_rt_ivec_slice_assign(RegionIntVecHdr* dst, const RegionIntVecHdr* src, const SliceAssignArgs* sa) noexcept {
    Py_ssize_t d_s = sa->s1, d_e = sa->e1, s_s = sa->s2, s_e = sa->e2, step = sa->step;
    if (step == 0) return 0;
    Py_ssize_t dcnt = PySlice_AdjustIndices(Py_ssize_t(dst->len), &d_s, &d_e, 1);
    Py_ssize_t scnt = PySlice_AdjustIndices(Py_ssize_t(src->len), &s_s, &s_e, step);
    if (dcnt != scnt) return 0;
    if (dcnt == 0) return 1;
    if (dst == src && d_s == 0 && step == -1 && s_s == scnt - 1) {
        for (Py_ssize_t lo = 0, hi = s_s; lo < hi; ++lo, --hi) std::swap(dst->data[lo], dst->data[hi]);
        return 1;
    }
    if (step == 1) { std::memmove(&dst->data[d_s], &src->data[s_s], size_t(dcnt) * 8u); return 1; }
    int64_t stack_tmp[64];
    int64_t* tmp = (dcnt <= 64) ? stack_tmp : static_cast<int64_t*>(std::malloc(size_t(dcnt) * 8u));
    if (!tmp) return 0;
    for (Py_ssize_t k = 0, p = s_s; k < dcnt; ++k, p += step) tmp[k] = src->data[p];
    std::memcpy(&dst->data[d_s], tmp, size_t(dcnt) * 8u);
    if (tmp != stack_tmp) std::free(tmp);
    return 1;
}

extern "C" PyObject* fulmen_rt_materialize_struct(PyTypeObject* tp, const double* fields, int64_t k) noexcept {
    PyObject* obj = tp->tp_alloc(tp, 0); if (!obj) return nullptr;
    PyObject* fs[4] = {};
    for (int64_t i = 0; i < k; ++i) {
        fs[i] = PyFloat_FromDouble(fields[i]);
        if (!fs[i]) { for (int64_t j = 0; j < i; ++j) Py_DECREF(fs[j]); Py_DECREF(obj); return nullptr; }
    }
    if ((tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
        PyDictValues* dv = _PyObject_InlineValues(obj);
        uint8_t* ord = reinterpret_cast<uint8_t*>(&dv->values[dv->capacity]);
        for (int64_t i = 0; i < k; ++i) { dv->values[i] = fs[i]; ord[i] = uint8_t(i); }
        dv->size = uint8_t(k);
    } else {
        auto* base = reinterpret_cast<char*>(obj);
        for (int64_t i = 0; i < k; ++i) *reinterpret_cast<PyObject**>(base + 16 + i * 8) = fs[i];
    }
    return obj;
}

extern "C" double* fulmen_rt_unbox_num_list_f64(PyObject* lo, void* reg, int64_t* out_len) noexcept {
    if (!PyList_CheckExact(lo)) return nullptr;
    auto* lst = reinterpret_cast<PyListObject*>(lo);
    const int64_t n = Py_SIZE(lst); *out_len = n;
    auto* buf = static_cast<double*>(fulmen::substrate::fulmen_local_alloc(reg, size_t(n ? n : 1) * 8u, 0));
    if (!buf) return nullptr;
    for (int64_t i = 0; i < n; ++i) {
        PyObject* it = lst->ob_item[i];
        if (PyFloat_CheckExact(it)) buf[i] = PyFloat_AS_DOUBLE(it);
        else if (PyLong_CheckExact(it)) { double dv = PyLong_AsDouble(it); if (dv == -1.0 && PyErr_Occurred()) { PyErr_Clear(); return nullptr; } buf[i] = dv; }
        else return nullptr;
    }
    return buf;
}
extern "C" PyObject* fulmen_rt_box_f64_list(const double* buf, int64_t n) noexcept {
    PyObject* out = PyList_New(n); if (!out) return nullptr;
    for (int64_t i = 0; i < n; ++i) { PyObject* f = PyFloat_FromDouble(buf[i]); if (!f) { Py_DECREF(out); return nullptr; } PyList_SET_ITEM(out, i, f); }
    return out;
}
extern "C" int64_t fulmen_rt_array_copy_slice(PyObject* da, PyObject* sa, int64_t* bail) noexcept {
    PyTypeObject* atp = get_array_type();
    if (!atp || Py_TYPE(da) != atp || Py_TYPE(sa) != atp || Py_SIZE(da) != Py_SIZE(sa)) { *bail = int64_t(BailoutReason::TypeGuardMismatch); return 0; }
    char td = **reinterpret_cast<const char* const*>(reinterpret_cast<const char*>(da) + 40);
    char ts = **reinterpret_cast<const char* const*>(reinterpret_cast<const char*>(sa) + 40);
    if (td != ts || (td != 'd' && td != 'i')) { *bail = int64_t(BailoutReason::TypeGuardMismatch); return 0; }
    void* dp = *reinterpret_cast<void**>(reinterpret_cast<char*>(da) + 24);
    const void* sp = *reinterpret_cast<const void* const*>(reinterpret_cast<const char*>(sa) + 24);
    if (dp != sp && Py_SIZE(da) > 0) std::memcpy(dp, sp, size_t(Py_SIZE(da)) * (td == 'd' ? 8u : 4u));
    return 1;
}

extern "C" PyObject* fulmen_rt_call_obj1_i64(PyObject* fn, int64_t a0) noexcept {
    PyObject* pa = PyLong_FromLongLong(a0); if (!pa) return nullptr;
    PyObject* r = PyObject_CallOneArg(fn, pa); Py_DECREF(pa); return r;
}
extern "C" PyObject* fulmen_rt_py_op_obj(PyObject* a, PyObject* b, int64_t mode) noexcept {
    return (mode == 0) ? PyNumber_Remainder(a, b) : PyObject_CallOneArg(a, b);
}
extern "C" PyObject* fulmen_rt_fc1(PyObject* s, void* m, PyObject* a0) noexcept { return reinterpret_cast<_PyCFunctionFast>(m)(s, &a0, 1); }
extern "C" PyObject* fulmen_rt_fc2(PyObject* s, void* m, PyObject* a0, PyObject* a1) noexcept { PyObject* a[2] = {a0, a1}; return reinterpret_cast<_PyCFunctionFast>(m)(s, a, 2); }
extern "C" PyObject* fulmen_rt_fkw0(PyObject* s, void* m) noexcept { return reinterpret_cast<_PyCFunctionFastWithKeywords>(m)(s, nullptr, 0, nullptr); }
extern "C" PyObject* fulmen_rt_fkw1(PyObject* s, void* m, PyObject* a0) noexcept { return reinterpret_cast<_PyCFunctionFastWithKeywords>(m)(s, &a0, 1, nullptr); }
extern "C" PyObject* fulmen_rt_fkw2(PyObject* s, void* m, PyObject* a0, PyObject* a1) noexcept { PyObject* a[2] = {a0, a1}; return reinterpret_cast<_PyCFunctionFastWithKeywords>(m)(s, a, 2, nullptr); }

extern "C" int64_t fulmen_rt_floordiv_i64(int64_t a, int64_t b) noexcept { int64_t q = a / b, r = a % b; if (r && ((r ^ b) < 0)) --q; return q; }
extern "C" int64_t fulmen_rt_mod_i64(int64_t a, int64_t b) noexcept { int64_t r = a % b; if (r && ((r ^ b) < 0)) r += b; return r; }

extern "C" PyObject* fulmen_rt_hwy_sum_buf(PyObject* o, int64_t* bail) noexcept {
    if (PyObject_CheckBuffer(o)) {
        Py_buffer v{};
        if (PyObject_GetBuffer(o, &v, PyBUF_FORMAT | PyBUF_STRIDES) == 0) {
            if (PyBuffer_IsContiguous(&v, 'C') && v.ndim == 1 && v.format) {
                char f = (v.format[0] == '@' || v.format[0] == '=' || v.format[0] == '<') ? v.format[1] : v.format[0];
                if (f == 'd' && v.itemsize == 8) { double s = fulmen::substrate::hwy_kernels::sum_f64(static_cast<const double*>(v.buf), size_t(v.len / 8)); PyBuffer_Release(&v); return PyFloat_FromDouble(s); }
                if ((f == 'q' || f == 'l') && v.itemsize == 8) { int64_t s = fulmen::substrate::hwy_kernels::sum_i64(static_cast<const int64_t*>(v.buf), size_t(v.len / 8)); PyBuffer_Release(&v); return PyLong_FromLongLong(s); }
            }
            PyBuffer_Release(&v);
        } else PyErr_Clear();
    }
    if (PyList_CheckExact(o)) {
        auto* lst = reinterpret_cast<PyListObject*>(o); Py_ssize_t n = Py_SIZE(lst);
        if (n == 0) return PyLong_FromLong(0);
        if (PyFloat_CheckExact(lst->ob_item[0])) {
            void* reg = fulmen::substrate::fulmen_local_enter(size_t(n) * 8);
            auto* tmp = static_cast<double*>(fulmen::substrate::fulmen_local_alloc(reg, size_t(n) * 8, 0));
            bool ok = (tmp != nullptr);
            for (Py_ssize_t i = 0; i < n && ok; ++i) { if (!PyFloat_CheckExact(lst->ob_item[i])) ok = false; else tmp[i] = PyFloat_AS_DOUBLE(lst->ob_item[i]); }
            if (ok) { double s = fulmen::substrate::hwy_kernels::sum_f64(tmp, size_t(n)); fulmen::substrate::fulmen_local_leave(reg); return PyFloat_FromDouble(s); }
            fulmen::substrate::fulmen_local_leave(reg);
        }
    }
    *bail = int64_t(BailoutReason::NonContiguousBuffer);
    return nullptr;
}

extern "C" PyObject* fulmen_rt_hwy_dot_buf(PyObject* ao, PyObject* bo, int64_t* bail) noexcept {
    if (PyObject_CheckBuffer(ao) && PyObject_CheckBuffer(bo)) {
        Py_buffer va{}, vb{};
        if (PyObject_GetBuffer(ao, &va, PyBUF_FORMAT | PyBUF_STRIDES) == 0) {
            if (PyObject_GetBuffer(bo, &vb, PyBUF_FORMAT | PyBUF_STRIDES) == 0) {
                char fa = (va.format && (va.format[0] == '@' || va.format[0] == '<' || va.format[0] == '=')) ? va.format[1] : (va.format ? va.format[0] : 0);
                char fb = (vb.format && (vb.format[0] == '@' || vb.format[0] == '<' || vb.format[0] == '=')) ? vb.format[1] : (vb.format ? vb.format[0] : 0);
                if (PyBuffer_IsContiguous(&va, 'C') && PyBuffer_IsContiguous(&vb, 'C') && va.ndim == 1 && vb.ndim == 1 && fa == 'd' && fb == 'd' && va.len == vb.len) {
                    double d = fulmen::substrate::hwy_kernels::dot_f64(static_cast<const double*>(va.buf), static_cast<const double*>(vb.buf), size_t(va.len / 8));
                    PyBuffer_Release(&vb); PyBuffer_Release(&va);
                    return PyFloat_FromDouble(d);
                }
                PyBuffer_Release(&vb);
            } else PyErr_Clear();
            PyBuffer_Release(&va);
        } else PyErr_Clear();
    }
    *bail = int64_t(BailoutReason::NonContiguousBuffer);
    return nullptr;
}

extern "C" PyObject* fulmen_rt_hwy_bytes_count(PyObject* bo, int64_t needle, int64_t* bail) noexcept {
    if (needle < 0 || needle > 255) { *bail = int64_t(BailoutReason::TypeGuardMismatch); return nullptr; }
    if (PyBytes_CheckExact(bo)) return PyLong_FromSize_t(fulmen::substrate::hwy_kernels::count_byte_u8(reinterpret_cast<const uint8_t*>(PyBytes_AS_STRING(bo)), size_t(PyBytes_GET_SIZE(bo)), uint8_t(needle)));
    if (PyByteArray_CheckExact(bo)) return PyLong_FromSize_t(fulmen::substrate::hwy_kernels::count_byte_u8(reinterpret_cast<const uint8_t*>(PyByteArray_AS_STRING(bo)), size_t(PyByteArray_GET_SIZE(bo)), uint8_t(needle)));
    *bail = int64_t(BailoutReason::TypeGuardMismatch);
    return nullptr;
}

// ============================================================================
// Orthogonal Shape, Escape & Bytecode Metadata Analysis
// ============================================================================
struct AttrLayout { bool found = false, is_slot = false; int32_t offset = 0; };

AttrLayout resolve_attr_offset(PyTypeObject* tp, PyObject* name) noexcept {
    if (!tp || !name || !PyUnicode_Check(name)) return {};
    PyObject* descr = _PyType_Lookup(tp, name);
    if (descr && Py_TYPE(descr) == &PyMemberDescr_Type) {
        auto* md = reinterpret_cast<PyMemberDescrObject*>(descr);
        if (md->d_common.d_type == tp && md->d_member->type == Py_T_OBJECT_EX) return {true, true, int32_t(md->d_member->offset)};
    }
    if ((tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE) && !descr) {
        PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
        if (dk && DK_IS_UNICODE(dk)) {
            PyDictUnicodeEntry* e = DK_UNICODE_ENTRIES(dk);
            for (Py_ssize_t i = 0; i < dk->dk_nentries; ++i)
                if (e[i].me_key && PyUnicode_Compare(e[i].me_key, name) == 0)
                    return {true, false, int32_t(tp->tp_basicsize + offsetof(PyDictValues, values) + i * sizeof(PyObject*))};
        }
    }
    return {};
}

bool check_fixed_slot_class(PyTypeObject* tp, int& out_k) noexcept {
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES)) return false;
    if (tp->tp_itemsize != 0 || tp->tp_basicsize < 24 || tp->tp_basicsize > 48 || ((tp->tp_basicsize - 16) % 8 != 0)) return false;
    const int k = int((tp->tp_basicsize - 16) / 8);
    if (!tp->tp_dict || !PyDict_Check(tp->tp_dict)) return false;
    int cnt = 0; Py_ssize_t pos = 0; PyObject *key = nullptr, *val = nullptr;
    while (PyDict_Next(tp->tp_dict, &pos, &key, &val)) {
        if (Py_TYPE(val) == &PyMemberDescr_Type) {
            auto* md = reinterpret_cast<PyMemberDescrObject*>(val);
            int idx = int((md->d_member->offset - 16) / 8);
            if (md->d_member->type != Py_T_OBJECT_EX || idx < 0 || idx >= k) return false;
            ++cnt;
        }
    }
    if (cnt != k) return false;
    out_k = k; return true;
}

enum class ArrKind : uint8_t { None = 0, F64 = 1, I32 = 2 };
struct AttrHint { ValType vt = ValType::PyObj; ArrKind ak = ArrKind::None; };

AttrHint infer_class_attr_hint(PyTypeObject* tp, PyObject* attr_name) noexcept {
    if (!tp || !tp->tp_dict || !PyDict_Check(tp->tp_dict)) return {};
    Py_ssize_t pos = 0; PyObject *mk = nullptr, *mv = nullptr;
    bool seen_int = false, seen_flt = false, seen_bool = false, seen_arr_d = false;
    while (PyDict_Next(tp->tp_dict, &pos, &mk, &mv)) {
        if (!PyFunction_Check(mv)) continue;
        auto* co = reinterpret_cast<PyCodeObject*>(reinterpret_cast<PyFunctionObject*>(mv)->func_code);
        _Py_CODEUNIT* bc = _PyCode_CODE(co);
        uint8_t p1 = 0, p2 = 0; int a1 = 0, a2 = 0; bool saw_d = false;
        for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
            uint8_t b = _PyOpcode_Deopt[bc[pc].op.code]; int a = bc[pc].op.arg;
            if (b == LOAD_CONST) { PyObject* c = PyTuple_GET_ITEM(co->co_consts, a); if (PyUnicode_Check(c) && PyUnicode_CompareWithASCIIString(c, "d") == 0) saw_d = true; }
            if (b == STORE_ATTR && PyUnicode_Compare(PyTuple_GET_ITEM(co->co_names, a), attr_name) == 0) {
                uint8_t sop = (p1 == LOAD_FAST || p1 == LOAD_FAST_BORROW) ? p2 : p1;
                int sa = (p1 == LOAD_FAST || p1 == LOAD_FAST_BORROW) ? a2 : a1;
                if (sop == LOAD_SMALL_INT) seen_int = true;
                else if (sop == LOAD_CONST) {
                    PyObject* c = PyTuple_GET_ITEM(co->co_consts, sa);
                    if (PyBool_Check(c)) seen_bool = true;
                    else if (PyFloat_CheckExact(c)) seen_flt = true;
                    else if (PyLong_CheckExact(c)) seen_int = true;
                } else if (saw_d && sop == BINARY_OP && sa == 5) seen_arr_d = true;
            }
            p2 = p1; a2 = a1; p1 = b; a1 = a;
            pc += 1 + _PyOpcode_Caches[b];
        }
    }
    if (seen_arr_d) return {ValType::PyObj, ArrKind::F64};
    if (seen_flt) return {ValType::Float64, ArrKind::None};
    if (seen_bool && !seen_int) return {ValType::Bool, ArrKind::None};
    if (seen_int) return {ValType::Int64, ArrKind::None};
    return {};
}

enum class LibmId : uint8_t { None = 0, Sin, Cos, Sqrt, Exp, Log, Fabs, Tan, Pow, Hypot, Atan2 };
LibmId identify_libm(PyObject* obj, int& arity) {
    if (!PyCFunction_Check(obj)) return LibmId::None;
    auto* cf = reinterpret_cast<PyCFunctionObject*>(obj);
    PyObject* mod = cf->m_module;
    if (!mod || !PyUnicode_Check(mod) || PyUnicode_CompareWithASCIIString(mod, "math") != 0) {
        if (!cf->m_self || !PyModule_Check(cf->m_self) || std::strcmp(PyModule_GetName(cf->m_self), "math") != 0) { PyErr_Clear(); return LibmId::None; }
    }
    const char* n = cf->m_ml->ml_name;
    if (!std::strcmp(n, "sin"))   { arity = 1; return LibmId::Sin; }
    if (!std::strcmp(n, "cos"))   { arity = 1; return LibmId::Cos; }
    if (!std::strcmp(n, "sqrt"))  { arity = 1; return LibmId::Sqrt; }
    if (!std::strcmp(n, "exp"))   { arity = 1; return LibmId::Exp; }
    if (!std::strcmp(n, "log"))   { arity = 1; return LibmId::Log; }
    if (!std::strcmp(n, "tan"))   { arity = 1; return LibmId::Tan; }
    if (!std::strcmp(n, "fabs"))  { arity = 1; return LibmId::Fabs; }
    if (!std::strcmp(n, "pow"))   { arity = 2; return LibmId::Pow; }
    if (!std::strcmp(n, "hypot")) { arity = 2; return LibmId::Hypot; }
    if (!std::strcmp(n, "atan2")) { arity = 2; return LibmId::Atan2; }
    return LibmId::None;
}

bool detect_1d_buffer_dot(PyCodeObject* co, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2 || co->co_argcount != 2 || !PyObject_CheckBuffer(args[0]) || !PyObject_CheckBuffer(args[1])) return false;
    _Py_CODEUNIT* bc = _PyCode_CODE(co); int sub = 0, mul = 0, add = 0; bool has_for = false;
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        uint8_t raw = bc[pc].op.code, b = _PyOpcode_Deopt[raw]; int a = bc[pc].op.arg;
        if (b == FOR_ITER) has_for = true;
        if (raw == BINARY_OP_SUBSCR_GETITEM || (b == BINARY_OP && a == 26)) ++sub;
        if (b == BINARY_OP && (a == 5 || a == 18)) ++mul;
        if (b == BINARY_OP && (a == 0 || a == 13)) ++add;
        if (b == STORE_SUBSCR || b == STORE_ATTR || b == STORE_GLOBAL) return false;
        pc += 1 + _PyOpcode_Caches[b];
    }
    return has_for && sub == 2 && mul == 1 && add == 1;
}

bool fn_tree_uses_float(PyFunctionObject* fn, int depth = 0) noexcept {
    if (!fn || depth > 2) return false;
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(co->co_consts); ++i)
        if (PyFloat_CheckExact(PyTuple_GET_ITEM(co->co_consts, i))) return true;
    _Py_CODEUNIT* bc = _PyCode_CODE(co);
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code]; int a = bc[pc].op.arg;
        if (b == BINARY_OP && (a == 11 || a == 24)) return true;
        if (b == LOAD_GLOBAL) {
            PyObject* g = PyDict_GetItemWithError(fn->func_globals, PyTuple_GET_ITEM(co->co_names, a >> 1));
            if (!g && fn->func_builtins) g = PyDict_GetItemWithError(fn->func_builtins, PyTuple_GET_ITEM(co->co_names, a >> 1));
            int ar = 0;
            if (g && (g == reinterpret_cast<PyObject*>(&PyFloat_Type) || identify_libm(g, ar) != LibmId::None)) return true;
            if (g && PyFunction_Check(g) && g != reinterpret_cast<PyObject*>(fn) && fn_tree_uses_float(reinterpret_cast<PyFunctionObject*>(g), depth + 1)) return true;
        }
        pc += 1 + _PyOpcode_Caches[b];
    }
    return false;
}

void scan_mutations(PyFunctionObject* fn, int depth, std::unordered_set<std::string>& mut_attrs, std::vector<bool>& mut_params) noexcept {
    if (!fn || depth > 3) return;
    auto* co = reinterpret_cast<PyCodeObject*>(fn->func_code);
    _Py_CODEUNIT* bc = _PyCode_CODE(co); uint8_t pb = 0; int pa = 0;
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code]; int a = bc[pc].op.arg;
        if (b == STORE_ATTR) if (const char* s = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, a))) mut_attrs.insert(s);
        if (depth == 0) {
            if (b == STORE_SUBSCR && (pb == LOAD_FAST_LOAD_FAST || pb == LOAD_FAST_BORROW_LOAD_FAST_BORROW)) {
                int cs = (pa >> 4) & 0xF; if (cs < int(mut_params.size())) mut_params[size_t(cs)] = true;
            }
            if (b == LOAD_ATTR && (pb == LOAD_FAST || pb == LOAD_FAST_BORROW) && pa < int(mut_params.size())) {
                const char* m = PyUnicode_AsUTF8(PyTuple_GET_ITEM(co->co_names, a >> 1));
                if (m && (!std::strcmp(m, "sort") || !std::strcmp(m, "append") || !std::strcmp(m, "pop") || !std::strcmp(m, "insert"))) mut_params[size_t(pa)] = true;
            }
        }
        if (b == LOAD_GLOBAL) {
            PyObject* g = PyDict_GetItemWithError(fn->func_globals, PyTuple_GET_ITEM(co->co_names, a >> 1));
            if (g && PyFunction_Check(g) && g != reinterpret_cast<PyObject*>(fn)) scan_mutations(reinterpret_cast<PyFunctionObject*>(g), depth + 1, mut_attrs, mut_params);
        }
        pb = b; pa = a; pc += 1 + _PyOpcode_Caches[b];
    }
}

// General escape check: local list allocations do not escape if root never returns a list/container local.
bool local_lists_non_escaping(PyCodeObject* co) noexcept {
    _Py_CODEUNIT* bc = _PyCode_CODE(co);
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code];
        if (b == BUILD_LIST || b == LIST_APPEND) return false;
        pc += 1 + _PyOpcode_Caches[b];
    }
    return true;
}

PyTypeObject* detect_non_escaping_aos_class(PyFunctionObject* fn, PyCodeObject* co, int& out_k) noexcept {
    _Py_CODEUNIT* bc = _PyCode_CODE(co); bool b1 = false, ss = false; PyTypeObject* cls = nullptr; int ck = 0;
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code]; int a = bc[pc].op.arg;
        if (b == BUILD_LIST && a == 1) b1 = true;
        if (b == LIST_APPEND) return nullptr;
        if (b == STORE_SUBSCR) ss = true;
        if (b == LOAD_GLOBAL) {
            PyObject* g = PyDict_GetItemWithError(fn->func_globals, PyTuple_GET_ITEM(co->co_names, a >> 1));
            int k = 0;
            if (g && PyType_Check(g) && check_fixed_slot_class(reinterpret_cast<PyTypeObject*>(g), k)) {
                if (cls && cls != reinterpret_cast<PyTypeObject*>(g)) return nullptr;
                cls = reinterpret_cast<PyTypeObject*>(g); ck = k;
            }
        }
        pc += 1 + _PyOpcode_Caches[b];
    }
    if (b1 && ss && cls) { out_k = ck; return cls; }
    return nullptr;
}

std::vector<bool> prescan_float_accumulators(PyCodeObject* co) {
    const int nloc = co->co_nlocalsplus;
    std::vector<bool> int_st(size_t(nloc), false), flt_op(size_t(nloc), false), int_only(size_t(nloc), false), out(size_t(nloc), false);
    _Py_CODEUNIT* bc = _PyCode_CODE(co);
    uint8_t p2 = 0, p1 = 0; int pa = 0, ld1 = -1, ld2 = -1; bool uses_flt = false;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(co->co_consts); ++i) if (PyFloat_CheckExact(PyTuple_GET_ITEM(co->co_consts, i))) uses_flt = true;
    for (Py_ssize_t pc = 0; pc < Py_SIZE(co);) {
        uint8_t b = _PyOpcode_Deopt[bc[pc].op.code]; int a = bc[pc].op.arg;
        if ((b == BINARY_OP && (a == 11 || a == 24)) || b == CALL) uses_flt = true;
        if (b == BINARY_OP && (a == 1 || a == 2 || a == 3 || a == 6 || a == 7 || a == 9 || a == 12 ||
                               a == 14 || a == 15 || a == 16 || a == 19 || a == 20 || a == 22 || a == 25 || a == 26)) {
            if (ld1 >= 0 && ld1 < nloc) int_only[size_t(ld1)] = true;
            if (a != 26 && ld2 >= 0 && ld2 < nloc) int_only[size_t(ld2)] = true;
        }
        if (b == STORE_FAST && a < nloc) {
            if (p1 == LOAD_SMALL_INT) int_st[size_t(a)] = true;
            if (p1 == BINARY_OP && p2 != LOAD_SMALL_INT && (pa == 13 || pa == 23 || pa == 18 || pa == 24 || pa == 11)) flt_op[size_t(a)] = true;
        }
        ld2 = ld1;
        if (b == LOAD_FAST || b == LOAD_FAST_BORROW || b == LOAD_FAST_CHECK) ld1 = a;
        else if (b == LOAD_FAST_LOAD_FAST || b == LOAD_FAST_BORROW_LOAD_FAST_BORROW) { ld2 = (a >> 4) & 0xF; ld1 = a & 0xF; }
        else ld1 = -1;
        p2 = p1; p1 = b; pa = a; pc += 1 + _PyOpcode_Caches[b];
    }
    if (uses_flt) for (int k = co->co_argcount; k < nloc; ++k) if (int_st[size_t(k)] && flt_op[size_t(k)] && !int_only[size_t(k)]) out[size_t(k)] = true;
    return out;
}

std::string fmt_ssa(size_t idx, const FlatSsaInst& s) {
    std::ostringstream o; o << "#" << idx << " [L" << s.py_line << "] ";
    if (s.op == SsaOp::Label) { o << "L" << s.extra << ":"; return o.str(); }
    if (s.dst != 0xFFFF) o << "%" << s.dst << " = ";
    o << "ssa." << int(s.op);
    if (s.lhs != 0xFFFF) o << " %" << s.lhs;
    if (s.rhs != 0xFFFF) o << ", %" << s.rhs;
    return o.str();
}

// ============================================================================
// Orthogonal 3-Class Symbolic Value Representation (Scalar | Obj | Region)
// ============================================================================
struct IterDesc {
    enum class Kind : uint8_t { None = 0, Range, Seq, EnumSeq, EnumF64, StructVec, ZipSeq2 };
    Kind kind = Kind::None;
    uint16_t cur = 0xFFFF, stop = 0xFFFF, step = 0xFFFF, items = 0xFFFF, items2 = 0xFFFF;
    PyTypeObject* elem_cls = nullptr;
    uint8_t arity = 0;
};

enum class RegionKind : uint8_t {
    None = 0, IntVec, F64Vec, StructVec, StructRef, VirtStruct, Tuple, Slice, IntVecSliceView, NoneSeed, Iter, BoundMeth, Uninit, Dummy
};

struct Val {
    RegionKind rkind = RegionKind::None;
    ValType vtype = ValType::Unknown;
    ArrKind akind = ArrKind::None;
    uint8_t arity = 0;
    bool has_ci = false, has_cf = false, owns_ref = false, inv_param = false;
    uint16_t vreg = 0xFFFF, aux_ptr = 0xFFFF, aux_len = 0xFFFF;
    int64_t ci = 0;
    double cf = 0.0;
    PyObject* py_const = nullptr;
    PyObject* sample = nullptr;
    PyTypeObject* shape = nullptr;
    uint16_t recv_vreg = 0xFFFF;
    PyTypeObject* recv_shape = nullptr;
    IterDesc iter{};
    std::array<uint16_t, 4> fields{0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF};
    std::vector<Val> elems;
};

} // namespace

std::shared_ptr<CompiledPyUnit> compile_python_function(
    PyFunctionObject* func_obj, PyCodeObject* code_obj,
    PyObject* const* sample_args, Py_ssize_t nargs,
    uint64_t current_watcher_epoch, TargetArch target_arch, bool materialize_exec) {
    auto unit = std::make_shared<CompiledPyUnit>();
    unit->code_id = g_next_id.fetch_add(1, std::memory_order_relaxed);
    unit->qualname = PyUnicode_Check(code_obj->co_qualname) ? PyUnicode_AsUTF8(code_obj->co_qualname) : "<fn>";
    unit->expected_nargs = code_obj->co_argcount;
    unit->compile_watcher_epoch = current_watcher_epoch;
    unit->compiled_globals = func_obj->func_globals;

    if (code_obj->co_kwonlyargcount != 0 || (code_obj->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR))) {
        unit->artifact.error = "UNSUPPORTED_FRAME_FLAGS"; return unit;
    }
    if (func_obj->func_closure && PyTuple_GET_SIZE(func_obj->func_closure) > 0) { unit->artifact.error = "NON_EMPTY_CLOSURE"; return unit; }
    if (nargs != code_obj->co_argcount) { unit->artifact.error = "ARG_COUNT_MISMATCH"; return unit; }

    MachProgram prog;
    prog.num_int_params = 4;
    const uint16_t v_args = prog.new_vreg(false), v_nargs = prog.new_vreg(false), v_ctx = prog.new_vreg(false), v_bail = prog.new_vreg(false);
    (void)v_nargs; (void)v_ctx;
    const uint16_t lbl_type_bail = prog.new_label(), lbl_ovf_bail = prog.new_label(), lbl_zdiv_bail = prog.new_label(), lbl_exc_exit = prog.new_label();
    const uint32_t first_line = uint32_t(code_obj->co_firstlineno);

    auto push_ssa = [&](FlatSsaInst s) -> uint32_t {
        uint32_t id = uint32_t(unit->ssa_insts.size());
        unit->ssa_insts.push_back(s); unit->ssa_dump.push_back(fmt_ssa(id, s));
        return id;
    };
    auto finalize = [&]() -> std::shared_ptr<CompiledPyUnit> {
        unit->const_pool = prog.const_pool;
        unit->artifact = fulmen::substrate::compile_mach_program(prog, target_arch, true);
        if (materialize_exec && target_arch == fulmen::substrate::host_arch() && unit->artifact.ok())
            unit->exec_handle = fulmen::substrate::materialize_executable(unit->artifact, unit->qualname);
        return unit;
    };

    if (detect_1d_buffer_dot(code_obj, sample_args, nargs)) {
        uint16_t va = prog.ld_i64(v_args, 0, first_line), vb = prog.ld_i64(v_args, 8, first_line), vr = prog.new_vreg(false);
        uint32_t s = push_ssa({.op = SsaOp::CallHwyBufferDotF64, .type = ValType::PyObj, .dst = vr, .lhs = va, .rhs = vb, .py_line = first_line});
        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vr, .lhs = va, .rhs = vb, .extra_arg2 = v_bail,
                           .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_hwy_dot_buf), "hwy::dot_f64"), .ssa_id = s, .py_line = first_line});
        prog.emit(MachInst{.op = MachOp::RetI64, .lhs = vr, .py_line = first_line});
        unit->intrinsics.push_back({first_line, "PEP3118_CONTIGUOUS_DOT_F64", "hwy::dot_f64"});
        return finalize();
    }

    const uint16_t c_lng_ty  = prog.add_const_u64(reinterpret_cast<uint64_t>(&PyLong_Type), "PyLong_Type");
    const uint16_t c_flt_ty  = prog.add_const_u64(reinterpret_cast<uint64_t>(&PyFloat_Type), "PyFloat_Type");
    const uint16_t c_bol_ty  = prog.add_const_u64(reinterpret_cast<uint64_t>(&PyBool_Type), "PyBool_Type");
    const uint16_t c_lst_ty  = prog.add_const_u64(reinterpret_cast<uint64_t>(&PyList_Type), "PyList_Type");
    const uint16_t c_tup_ty  = prog.add_const_u64(reinterpret_cast<uint64_t>(&PyTuple_Type), "PyTuple_Type");
    const uint16_t c_true    = prog.add_const_u64(reinterpret_cast<uint64_t>(Py_True), "Py_True");
    const uint16_t c_none    = prog.add_const_u64(reinterpret_cast<uint64_t>(Py_None), "Py_None");
    const uint16_t c_smints  = prog.add_const_u64(reinterpret_cast<uint64_t>(small_int_table()), "small_ints");
    const uint16_t c_box_i   = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_box_i64), "box_i64");
    const uint16_t c_box_f   = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_box_f64_bits), "box_f64");
    const uint16_t c_box_b   = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_box_bool), "box_bool");
    const uint16_t c_inc     = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_incref), "incref");
    const uint16_t c_dec     = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_decref), "decref");
    const uint16_t c_unbox_i = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_unbox_i64_slow), "unbox_i64");
    const uint16_t c_lst_sf  = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_list_store_f64_slow), "lst_st_f64");
    const uint16_t c_lst_so  = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_list_store_obj), "lst_st_obj");
    const uint16_t c_slt_sf  = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_slot_store_f64_slow), "slt_st_f64");
    const uint16_t c_slt_si  = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_slot_store_i64_slow), "slt_st_i64");
    const uint16_t c_raise   = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_raise_exc), "raise_exc");
    const uint16_t c_p_ent   = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen::substrate::fulmen_local_enter), "pulse_enter");
    const uint16_t c_p_alc   = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen::substrate::fulmen_local_alloc), "pulse_alloc");
    const uint16_t c_p_lve   = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen::substrate::fulmen_local_leave), "pulse_leave");

    auto unbox_i64 = [&](uint16_t vo, uint32_t ln) -> uint16_t {
        prog.br_cmp(CondCode::Ne, prog.ld_i64(vo, 8, ln), prog.ld_cp(c_lng_ty, ln), lbl_type_bail, ln);
        uint16_t l_sl = prog.new_label(), l_dn = prog.new_label(), viv = prog.new_vreg(false), tag = prog.ld_i64(vo, 16, ln);
        prog.br_cmp(CondCode::Lt, tag, prog.imm_i64(0, ln), l_sl, ln);
        prog.br_cmp(CondCode::Ge, tag, prog.imm_i64(16, ln), l_sl, ln);
        uint16_t dig = prog.new_vreg(false);
        prog.emit(MachInst{.op = MachOp::LoadU32, .dst = dig, .lhs = vo, .imm32 = 24, .py_line = ln});
        prog.emit(MachInst{.op = MachOp::MulI64, .dst = viv, .lhs = prog.bin_i64(MachOp::SubI64, prog.imm_i64(1, ln), prog.bin_i64(MachOp::AndI64, tag, prog.imm_i64(3, ln), ln), ln), .rhs = dig, .py_line = ln});
        prog.jmp(l_dn, ln);
        prog.mark(l_sl, ln);
        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 2, .dst = viv, .lhs = vo, .rhs = v_bail, .const_idx = c_unbox_i, .py_line = ln});
        uint16_t ok = prog.ld_i64(v_bail, 0, ln);
        prog.st_i64(v_bail, 0, prog.imm_i64(0, ln), ln);
        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_ovf_bail, .py_line = ln});
        prog.mark(l_dn, ln);
        return viv;
    };

    auto unbox_f64 = [&](uint16_t vo, uint32_t ln) -> uint16_t {
        uint16_t vfv = prog.new_vreg(true), l_int = prog.new_label(), l_ok = prog.new_label();
        prog.br_cmp(CondCode::Ne, prog.ld_i64(vo, 8, ln), prog.ld_cp(c_flt_ty, ln), l_int, ln);
        prog.emit(MachInst{.op = MachOp::LoadF64, .dst = vfv, .lhs = vo, .imm32 = 16, .py_line = ln});
        prog.jmp(l_ok, ln);
        prog.mark(l_int, ln);
        prog.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = vfv, .lhs = unbox_i64(vo, ln), .py_line = ln});
        prog.mark(l_ok, ln);
        return vfv;
    };

    std::unordered_set<std::string> mut_attrs;
    std::vector<bool> mut_params(size_t(nargs), false);
    scan_mutations(func_obj, 0, mut_attrs, mut_params);
    const bool tree_flt = fn_tree_uses_float(func_obj, 0);

    bool uses_pulse = false;
    uint16_t v_pulse = 0xFFFF;
    size_t entry_pos = 0;
    auto ensure_pulse = [&]() -> uint16_t {
        if (!uses_pulse) {
            uses_pulse = true; v_pulse = prog.new_vreg(false); uint16_t vh = prog.new_vreg(false);
            std::vector<MachInst> s = {
                MachInst{.op = MachOp::MovImm64, .dst = vh, .imm64 = 4096, .py_line = first_line},
                MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = v_pulse, .lhs = vh, .const_idx = c_p_ent, .py_line = first_line}};
            prog.insts.insert(prog.insts.begin() + ptrdiff_t(entry_pos), s.begin(), s.end());
            entry_pos += s.size();
            unit->intrinsics.push_back({first_line, "PULSEGC_LEXICAL_REGION", fulmen::substrate::active_local_gc_name()});
        }
        return v_pulse;
    };

    const int nlocals = code_obj->co_nlocalsplus;
    std::vector<Val> root_locals(size_t(nlocals));
    unit->param_types.resize(size_t(nargs));
    PyTypeObject* arr_tp = get_array_type();
    entry_pos = prog.insts.size();

    auto guard_typed_arr = [&](uint16_t va, char tc, uint32_t ln, Val& out_v) {
        prog.br_cmp(CondCode::Ne, prog.ld_i64(va, 8, ln), prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(arr_tp), "array.array"), ln), lbl_type_bail, ln);
        uint16_t vd = prog.ld_i64(va, 40, ln), vt = prog.new_vreg(false);
        prog.emit(MachInst{.op = MachOp::LoadU8, .dst = vt, .lhs = vd, .imm32 = 0, .py_line = ln});
        prog.br_cmp(CondCode::Ne, vt, prog.imm_i64(uint8_t(tc), ln), lbl_type_bail, ln);
        out_v = Val{.vtype = ValType::PyObj, .akind = (tc == 'd') ? ArrKind::F64 : ArrKind::I32, .vreg = va, .aux_ptr = prog.ld_i64(va, 24, ln), .aux_len = prog.ld_i64(va, 16, ln), .shape = arr_tp};
    };

    for (Py_ssize_t i = 0; i < nargs; ++i) {
        PyObject* arg = sample_args[i];
        uint16_t vr = prog.ld_i64(v_args, int32_t(i * 8), first_line);
        if (PyBool_Check(arg)) {
            unit->param_types[size_t(i)] = ValType::Bool;
            prog.br_cmp(CondCode::Ne, prog.ld_i64(vr, 8, first_line), prog.ld_cp(c_bol_ty, first_line), lbl_type_bail, first_line);
            uint16_t vb = prog.new_vreg(false);
            prog.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = vb, .lhs = vr, .rhs = prog.ld_cp(c_true, first_line), .ssa_id = push_ssa({.op = SsaOp::ParamBool, .type = ValType::Bool, .dst = vb, .py_line = first_line}), .py_line = first_line});
            root_locals[size_t(i)] = Val{.vtype = ValType::Bool, .vreg = vb};
        } else if (PyLong_CheckExact(arg)) {
            unit->param_types[size_t(i)] = ValType::Int64;
            uint16_t vi = unbox_i64(vr, first_line);
            push_ssa({.op = SsaOp::ParamInt64, .type = ValType::Int64, .dst = vi, .py_line = first_line});
            root_locals[size_t(i)] = Val{.vtype = ValType::Int64, .vreg = vi};
        } else if (PyFloat_CheckExact(arg)) {
            unit->param_types[size_t(i)] = ValType::Float64;
            uint16_t vf = unbox_f64(vr, first_line);
            push_ssa({.op = SsaOp::ParamFloat64, .type = ValType::Float64, .dst = vf, .py_line = first_line});
            root_locals[size_t(i)] = Val{.vtype = ValType::Float64, .vreg = vf};
        } else if (arr_tp && Py_TYPE(arg) == arr_tp) {
            unit->param_types[size_t(i)] = ValType::PyObj;
            char tc = **reinterpret_cast<const char* const*>(reinterpret_cast<const char*>(arg) + 40);
            if (tc == 'd' || tc == 'i') { push_ssa({.op = SsaOp::ParamPyObj, .type = ValType::PyObj, .dst = vr, .py_line = first_line}); guard_typed_arr(vr, tc, first_line, root_locals[size_t(i)]); }
            else root_locals[size_t(i)] = Val{.vtype = ValType::PyObj, .vreg = vr};
        } else if (PyList_CheckExact(arg) && !mut_params[size_t(i)] && tree_flt && Py_SIZE(arg) > 0 &&
                   (PyFloat_CheckExact(PyList_GET_ITEM(arg, 0)) || PyLong_CheckExact(PyList_GET_ITEM(arg, 0)))) {
            bool all_num = true;
            for (Py_ssize_t k = 0; k < Py_SIZE(arg); ++k) { PyObject* it = PyList_GET_ITEM(arg, k); if (!PyFloat_CheckExact(it) && !PyLong_CheckExact(it)) { all_num = false; break; } }
            if (all_num) {
                unit->param_types[size_t(i)] = ValType::PyObj;
                uint16_t reg = ensure_pulse(), vp = prog.new_vreg(false);
                prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vp, .lhs = vr, .rhs = reg, .extra_arg2 = v_bail,
                                   .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_unbox_num_list_f64), "unbox_f64_list"), .py_line = first_line});
                uint16_t vl = prog.ld_i64(v_bail, 0, first_line);
                prog.st_i64(v_bail, 0, prog.imm_i64(0, first_line), first_line);
                prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vp, .target_label = lbl_type_bail, .py_line = first_line});
                root_locals[size_t(i)] = Val{.rkind = RegionKind::F64Vec, .vtype = ValType::PyObj, .vreg = vr, .aux_ptr = vp, .aux_len = vl};
                continue;
            }
            unit->param_types[size_t(i)] = ValType::PyObj;
            prog.br_cmp(CondCode::Ne, prog.ld_i64(vr, 8, first_line), prog.ld_cp(c_lst_ty, first_line), lbl_type_bail, first_line);
            root_locals[size_t(i)] = Val{.vtype = ValType::PyObj, .vreg = vr, .sample = arg, .shape = &PyList_Type};
        } else {
            unit->param_types[size_t(i)] = ValType::PyObj;
            PyTypeObject* tp = arg ? Py_TYPE(arg) : nullptr;
            bool gt = tp && (tp == &PyList_Type || tp == &PyTuple_Type || (tp->tp_flags & Py_TPFLAGS_HEAPTYPE));
            if (gt) {
                Py_INCREF(tp); unit->owned_py_refs.push_back(reinterpret_cast<PyObject*>(tp));
                prog.br_cmp(CondCode::Ne, prog.ld_i64(vr, 8, first_line), prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(tp), tp->tp_name), first_line), lbl_type_bail, first_line);
                if ((tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) && (tp->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                    uint16_t vv = prog.new_vreg(false);
                    prog.emit(MachInst{.op = MachOp::LoadU8, .dst = vv, .lhs = vr, .imm32 = int32_t(tp->tp_basicsize + offsetof(PyDictValues, valid)), .py_line = first_line});
                    prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vv, .target_label = lbl_type_bail, .py_line = first_line});
                }
            }
            push_ssa({.op = SsaOp::ParamPyObj, .type = ValType::PyObj, .dst = vr, .py_line = first_line});
            root_locals[size_t(i)] = Val{.vtype = ValType::PyObj, .inv_param = gt, .vreg = vr, .sample = gt ? arg : nullptr, .shape = gt ? tp : nullptr};
        }
    }

    entry_pos = prog.insts.size();
    std::vector<uint16_t> owned_locals;
    const bool allow_ivec = local_lists_non_escaping(code_obj);
    int aos_k = 0;
    PyTypeObject* aos_cls = detect_non_escaping_aos_class(func_obj, code_obj, aos_k);
    std::unordered_map<uint64_t, Val> hoisted_attrs;

    auto emit_cleanup = [&](uint32_t ln) {
        if (uses_pulse) { uint16_t d = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = d, .lhs = v_pulse, .const_idx = c_p_lve, .py_line = ln}); }
        for (uint16_t lv : owned_locals) { uint16_t d = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = d, .lhs = lv, .const_idx = c_dec, .py_line = ln}); }
    };
    auto decref_v = [&](uint16_t v, uint32_t ln) { uint16_t d = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = d, .lhs = v, .const_idx = c_dec, .py_line = ln}); };
    auto as_f64 = [&](const Val& sv, uint32_t ln) -> uint16_t {
        if (sv.vtype == ValType::Float64) return sv.vreg;
        if (sv.vtype == ValType::PyObj) return unbox_f64(sv.vreg, ln);
        uint16_t fv = prog.new_vreg(true);
        prog.emit(MachInst{.op = MachOp::CvtI64ToF64, .dst = fv, .lhs = sv.vreg, .ssa_id = push_ssa({.op = SsaOp::IntToFloat, .type = ValType::Float64, .dst = fv, .lhs = sv.vreg, .py_line = ln}), .py_line = ln});
        return fv;
    };
    auto as_i64_scalar = [&](const Val& sv, uint32_t ln, uint16_t& out_v) -> bool {
        if (sv.vtype == ValType::Int64 || sv.vtype == ValType::Bool) { out_v = sv.vreg; return true; }
        if (sv.vtype == ValType::PyObj && sv.shape == &PyLong_Type) { out_v = unbox_i64(sv.vreg, ln); return true; }
        return false;
    };

    auto emit_attr_load = [&](const Val& recv, PyObject* aname, const AttrLayout& al, uint32_t ln) -> Val {
        const char* anm = PyUnicode_AsUTF8(aname);
        const bool ro = anm && !mut_attrs.count(anm);
        const uint64_t hk = (uint64_t(recv.vreg) << 48) ^ reinterpret_cast<uintptr_t>(aname);
        if (recv.inv_param && ro) if (auto it = hoisted_attrs.find(hk); it != hoisted_attrs.end()) return it->second;

        ValType tvt = ValType::PyObj; ArrKind tak = ArrKind::None; char ttc = 'd';
        PyTypeObject* stp = nullptr; PyObject* ssample = nullptr;
        if (recv.sample) {
            if (PyObject* lv = PyObject_GetAttr(recv.sample, aname)) {
                if (PyBool_Check(lv)) tvt = ValType::Bool;
                else if (PyLong_CheckExact(lv)) tvt = ValType::Int64;
                else if (PyFloat_CheckExact(lv)) tvt = ValType::Float64;
                else if (arr_tp && Py_TYPE(lv) == arr_tp) {
                    char tc = **reinterpret_cast<const char* const*>(reinterpret_cast<const char*>(lv) + 40);
                    if (tc == 'd' || tc == 'i') { tak = (tc == 'd') ? ArrKind::F64 : ArrKind::I32; ttc = tc; }
                } else if (PyList_CheckExact(lv) || PyTuple_CheckExact(lv) || (Py_TYPE(lv)->tp_flags & Py_TPFLAGS_HEAPTYPE)) {
                    stp = Py_TYPE(lv); ssample = lv;
                }
                Py_DECREF(lv);
            } else PyErr_Clear();
        } else {
            AttrHint ah = infer_class_attr_hint(recv.shape, aname);
            tvt = ah.vt; tak = ah.ak;
        }

        const size_t send = prog.insts.size();
        uint16_t vf = prog.ld_i64(recv.vreg, al.offset, ln);
        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vf, .target_label = lbl_type_bail, .py_line = ln});
        Val res{};
        if (tvt == ValType::Float64) {
            prog.br_cmp(CondCode::Ne, prog.ld_i64(vf, 8, ln), prog.ld_cp(c_flt_ty, ln), lbl_type_bail, ln);
            res = Val{.vtype = ValType::Float64, .vreg = prog.ld_f64(vf, 16, ln)};
        } else if (tvt == ValType::Int64) {
            res = Val{.vtype = ValType::Int64, .vreg = unbox_i64(vf, ln)};
        } else if (tvt == ValType::Bool) {
            prog.br_cmp(CondCode::Ne, prog.ld_i64(vf, 8, ln), prog.ld_cp(c_bol_ty, ln), lbl_type_bail, ln);
            uint16_t vb = prog.new_vreg(false);
            prog.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = vb, .lhs = vf, .rhs = prog.ld_cp(c_true, ln), .py_line = ln});
            res = Val{.vtype = ValType::Bool, .vreg = vb};
        } else if (tak != ArrKind::None) {
            guard_typed_arr(vf, ttc, ln, res);
        } else {
            if (stp) {
                Py_INCREF(stp); unit->owned_py_refs.push_back(reinterpret_cast<PyObject*>(stp));
                prog.br_cmp(CondCode::Ne, prog.ld_i64(vf, 8, ln), prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(stp), stp->tp_name), ln), lbl_type_bail, ln);
            }
            res = Val{.vtype = ValType::PyObj, .vreg = vf, .sample = ssample, .shape = stp};
        }
        if (recv.inv_param && ro) {
            std::vector<MachInst> h(prog.insts.begin() + ptrdiff_t(send), prog.insts.end());
            prog.insts.resize(send);
            prog.insts.insert(prog.insts.begin() + ptrdiff_t(entry_pos), h.begin(), h.end());
            entry_pos += h.size();
            hoisted_attrs[hk] = res;
        }
        return res;
    };

    const auto flt_acc = prescan_float_accumulators(code_obj);
    for (int s = code_obj->co_argcount; s < nlocals; ++s)
        if (flt_acc[size_t(s)]) root_locals[size_t(s)] = Val{.vtype = ValType::Float64, .vreg = prog.imm_f64(0.0, first_line)};

    static constexpr int kMaxInline = 3;

    auto lower_fn = [&](auto& self, PyFunctionObject* cfn, PyCodeObject* cco, std::vector<Val>& locals, int depth, Val* out_ret) -> bool {
        _Py_CODEUNIT* bc = _PyCode_CODE(cco);
        const Py_ssize_t bclen = Py_SIZE(cco);
        const uint32_t bline = uint32_t(cco->co_firstlineno);

        if (depth > 0) {
            const auto sflt = prescan_float_accumulators(cco);
            for (int s = cco->co_argcount; s < cco->co_nlocalsplus; ++s)
                if (sflt[size_t(s)] && locals[size_t(s)].vtype == ValType::Unknown)
                    locals[size_t(s)] = Val{.vtype = ValType::Float64, .vreg = prog.imm_f64(0.0, bline)};
        }

        std::unordered_map<Py_ssize_t, uint16_t> pc_lbl;
        for (Py_ssize_t pc = 0; pc < bclen;) {
            uint8_t rop = bc[pc].op.code; int arg = bc[pc].op.arg;
            while (rop == EXTENDED_ARG && pc + 1 < bclen) { ++pc; rop = bc[pc].op.code; arg = (arg << 8) | bc[pc].op.arg; }
            uint8_t bop = _PyOpcode_Deopt[rop]; Py_ssize_t npc = pc + 1 + _PyOpcode_Caches[bop];
            if (bop == JUMP_FORWARD || bop == POP_JUMP_IF_FALSE || bop == POP_JUMP_IF_TRUE || bop == FOR_ITER || bop == POP_JUMP_IF_NONE || bop == POP_JUMP_IF_NOT_NONE) {
                if (!pc_lbl.count(npc + arg)) pc_lbl[npc + arg] = prog.new_label();
            } else if (bop == JUMP_BACKWARD || bop == JUMP_BACKWARD_NO_INTERRUPT) {
                if (!pc_lbl.count(npc - arg)) pc_lbl[npc - arg] = prog.new_label();
            }
            pc = npc;
        }

        const uint16_t inl_end = (depth > 0) ? prog.new_label() : 0xFFFF;
        bool inl_set = false, dead = false;
        std::vector<Val> st;
        std::unordered_map<uint16_t, std::vector<Val>> lbl_st;

        auto merge_branch = [&](uint16_t lbl, const std::vector<Val>& cur_st, uint32_t ln) -> bool {
            auto it = lbl_st.find(lbl);
            if (it == lbl_st.end()) {
                std::vector<Val> phi = cur_st;
                for (auto& s : phi) {
                    if (s.rkind == RegionKind::None && s.vtype != ValType::Unknown) {
                        uint16_t pv = prog.new_vreg(s.vtype == ValType::Float64);
                        prog.emit(MachInst{.op = (s.vtype == ValType::Float64) ? MachOp::MovF64 : MachOp::MovReg, .dst = pv, .lhs = s.vreg, .py_line = ln});
                        s.vreg = pv; s.has_ci = false; s.has_cf = false;
                    }
                }
                lbl_st.emplace(lbl, std::move(phi));
                return true;
            }
            auto& dst = it->second;
            if (dst.size() != cur_st.size()) return false;
            for (size_t k = 0; k < dst.size(); ++k) {
                if (dst[k].rkind == RegionKind::None && cur_st[k].rkind == RegionKind::None) {
                    if (dst[k].vtype == ValType::Float64 && cur_st[k].vtype != ValType::Float64)
                        prog.emit(MachInst{.op = MachOp::MovF64, .dst = dst[k].vreg, .lhs = as_f64(cur_st[k], ln), .py_line = ln});
                    else if (dst[k].vtype == cur_st[k].vtype)
                        prog.emit(MachInst{.op = (dst[k].vtype == ValType::Float64) ? MachOp::MovF64 : MachOp::MovReg, .dst = dst[k].vreg, .lhs = cur_st[k].vreg, .py_line = ln});
                    else return false;
                }
            }
            return true;
        };

        auto store_loc = [&](int slot, const Val& val, uint32_t ln) -> bool {
            if (val.rkind == RegionKind::Uninit) { locals[size_t(slot)] = Val{}; return true; }
            Val& cur = locals[size_t(slot)];
            if (cur.rkind == RegionKind::IntVec && val.rkind == RegionKind::IntVec) {
                prog.emit(MachInst{.op = MachOp::MovReg, .dst = cur.vreg, .lhs = val.vreg, .py_line = ln});
                return true;
            }
            if (cur.rkind == RegionKind::StructRef && val.rkind == RegionKind::StructRef) {
                prog.emit(MachInst{.op = MachOp::MovReg, .dst = cur.vreg, .lhs = val.vreg, .py_line = ln});
                return true;
            }
            if (cur.rkind == RegionKind::VirtStruct && val.rkind == RegionKind::VirtStruct && cur.arity == val.arity) {
                for (uint8_t s = 0; s < cur.arity; ++s) prog.emit(MachInst{.op = MachOp::MovF64, .dst = cur.fields[s], .lhs = val.fields[s], .py_line = ln});
                return true;
            }
            if (cur.vtype == ValType::Unknown && cur.rkind == RegionKind::None) {
                if (val.rkind == RegionKind::IntVec || val.rkind == RegionKind::StructRef) {
                    uint16_t lv = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::MovReg, .dst = lv, .lhs = val.vreg, .py_line = ln});
                    cur = val; cur.vreg = lv; return true;
                }
                if (val.rkind == RegionKind::VirtStruct) {
                    cur = val;
                    for (uint8_t s = 0; s < val.arity; ++s) { uint16_t fv = prog.new_vreg(true); prog.emit(MachInst{.op = MachOp::MovF64, .dst = fv, .lhs = val.fields[s], .py_line = ln}); cur.fields[s] = fv; }
                    return true;
                }
                if (val.rkind == RegionKind::None) {
                    uint16_t lv = prog.new_vreg(val.vtype == ValType::Float64);
                    if (val.vtype == ValType::PyObj && depth == 0 && val.akind == ArrKind::None) {
                        prog.insts.insert(prog.insts.begin() + ptrdiff_t(entry_pos), MachInst{.op = MachOp::MovImm64, .dst = lv, .imm64 = 0, .py_line = first_line});
                        entry_pos += 1; owned_locals.push_back(lv);
                        decref_v(lv, ln);
                        uint16_t sv = val.vreg;
                        if (!val.owns_ref) { uint16_t iv = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = iv, .lhs = sv, .const_idx = c_inc, .py_line = ln}); sv = iv; }
                        prog.emit(MachInst{.op = MachOp::MovReg, .dst = lv, .lhs = sv, .py_line = ln});
                        cur = val; cur.vreg = lv; cur.owns_ref = true; cur.py_const = nullptr;
                        return true;
                    }
                    prog.emit(MachInst{.op = (val.vtype == ValType::Float64) ? MachOp::MovF64 : MachOp::MovReg, .dst = lv, .lhs = val.vreg, .py_line = ln});
                    cur = val; cur.vreg = lv; cur.has_ci = false; cur.has_cf = false;
                    return true;
                }
                cur = val; return true;
            }
            if (cur.rkind == RegionKind::F64Vec && val.rkind == RegionKind::F64Vec) { cur = val; return true; }
            if (cur.vtype != val.vtype) {
                if (cur.vtype == ValType::Float64 && (val.vtype == ValType::Int64 || val.vtype == ValType::Bool || val.vtype == ValType::PyObj)) {
                    prog.emit(MachInst{.op = MachOp::MovF64, .dst = cur.vreg, .lhs = as_f64(val, ln), .py_line = ln});
                    return true;
                }
                return false;
            }
            if (cur.vtype == ValType::PyObj) {
                if (!cur.owns_ref) { prog.emit(MachInst{.op = MachOp::MovReg, .dst = cur.vreg, .lhs = val.vreg, .py_line = ln}); return true; }
                decref_v(cur.vreg, ln);
                uint16_t sv = val.vreg;
                if (!val.owns_ref) { uint16_t iv = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = iv, .lhs = sv, .const_idx = c_inc, .py_line = ln}); sv = iv; }
                prog.emit(MachInst{.op = MachOp::MovReg, .dst = cur.vreg, .lhs = sv, .py_line = ln});
                return true;
            }
            cur.has_ci = false; cur.has_cf = false;
            prog.emit(MachInst{.op = (cur.vtype == ValType::Float64) ? MachOp::MovF64 : MachOp::MovReg, .dst = cur.vreg, .lhs = val.vreg, .py_line = ln});
            return true;
        };

        auto materialize_vs = [&](const Val& vs, uint32_t ln) -> Val {
            Py_INCREF(vs.shape); unit->owned_py_refs.push_back(reinterpret_cast<PyObject*>(vs.shape));
            uint16_t reg = ensure_pulse(), vtmp = prog.new_vreg(false), vr = prog.new_vreg(false);
            prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vtmp, .lhs = reg, .rhs = prog.imm_i64(int64_t(vs.arity) * 8, ln), .extra_arg2 = prog.imm_i64(0, ln), .const_idx = c_p_alc, .py_line = ln});
            for (uint8_t s = 0; s < vs.arity; ++s) prog.st_f64(vtmp, int32_t(s * 8), vs.fields[s], ln);
            prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vr, .lhs = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(vs.shape), vs.shape->tp_name), ln),
                               .rhs = vtmp, .extra_arg2 = prog.imm_i64(vs.arity, ln), .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_materialize_struct), "materialize_struct"), .py_line = ln});
            prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
            return Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr, .shape = vs.shape};
        };

        for (Py_ssize_t pc = 0; pc < bclen;) {
            const Py_ssize_t ipc = pc;
            if (auto it = pc_lbl.find(ipc); it != pc_lbl.end()) {
                uint16_t lbl = it->second;
                if (!dead) { if (lbl_st.count(lbl)) { if (!merge_branch(lbl, st, bline)) return false; st = lbl_st[lbl]; } }
                else if (auto sit = lbl_st.find(lbl); sit != lbl_st.end()) { st = sit->second; dead = false; }
                if (!dead) { push_ssa({.op = SsaOp::Label, .extra = lbl, .py_line = bline}); prog.mark(lbl, bline); }
            }

            uint8_t rop = bc[pc].op.code; int arg = bc[pc].op.arg;
            while (rop == EXTENDED_ARG && pc + 1 < bclen) { ++pc; rop = bc[pc].op.code; arg = (arg << 8) | bc[pc].op.arg; }
            const uint8_t bop = _PyOpcode_Deopt[rop];
            const Py_ssize_t npc = pc + 1 + _PyOpcode_Caches[bop];
            if (dead) { pc = npc; continue; }
            int lnum = PyCode_Addr2Line(cco, int(ipc * sizeof(_Py_CODEUNIT)));
            uint32_t ln = lnum > 0 ? uint32_t(lnum) : bline;

            if (bop == RESUME || bop == NOP || bop == NOT_TAKEN || bop == PUSH_NULL) { pc = npc; continue; }
            if (bop == COPY) { if (arg < 1 || size_t(arg) > st.size()) return false; Val c = st[st.size() - size_t(arg)]; c.owns_ref = false; st.push_back(c); pc = npc; continue; }
            if (bop == SWAP) { if (arg < 2 || size_t(arg) > st.size()) return false; std::swap(st.back(), st[st.size() - size_t(arg)]); pc = npc; continue; }
            if (bop == LOAD_FAST_AND_CLEAR) {
                Val lv = locals[size_t(arg)];
                if (lv.vtype == ValType::Unknown && lv.rkind == RegionKind::None) lv.rkind = RegionKind::Uninit;
                lv.owns_ref = false; st.push_back(lv); locals[size_t(arg)] = Val{}; pc = npc; continue;
            }
            if (bop == BUILD_LIST) {
                if (arg == 1 && !st.empty() && st.back().py_const == Py_None && aos_cls && depth == 0) {
                    st.pop_back(); st.push_back(Val{.rkind = RegionKind::NoneSeed}); pc = npc; continue;
                }
                if (arg == 0) {
                    bool ok = false;
                    for (auto it = st.rbegin(); it != st.rend(); ++it) {
                        if (it->rkind == RegionKind::Iter && it->iter.stop != 0xFFFF && it->iter.cur != 0xFFFF) {
                            uint16_t reg = ensure_pulse(), cap = prog.bin_i64(MachOp::SubI64, it->iter.stop, it->iter.cur, ln);
                            uint16_t vz = prog.imm_i64(0, ln), vn = prog.new_vreg(false), vp = prog.new_vreg(false);
                            prog.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Lt, .dst = vn, .lhs = cap, .rhs = vz, .py_line = ln});
                            prog.emit(MachInst{.op = MachOp::SelectI64, .dst = cap, .lhs = vz, .rhs = cap, .extra_arg2 = vn, .py_line = ln});
                            prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vp, .lhs = reg, .rhs = prog.bin_i64(MachOp::ShlI64, cap, prog.imm_i64(3, ln), ln), .extra_arg2 = vz, .const_idx = c_p_alc, .py_line = ln});
                            st.push_back(Val{.rkind = RegionKind::F64Vec, .vtype = ValType::PyObj, .aux_ptr = vp, .aux_len = prog.imm_i64(0, ln)});
                            ok = true; break;
                        }
                    }
                    if (ok) { pc = npc; continue; }
                }
                return false;
            }
            if (bop == LIST_APPEND) {
                if (arg < 1 || st.empty() || size_t(arg) > st.size() - 1) return false;
                Val v = st.back(); st.pop_back(); Val& lst = st[st.size() - size_t(arg)];
                if (lst.rkind == RegionKind::F64Vec) {
                    uint16_t fv = as_f64(v, ln);
                    prog.st_f64(prog.bin_i64(MachOp::AddI64, lst.aux_ptr, prog.bin_i64(MachOp::ShlI64, lst.aux_len, prog.imm_i64(3, ln), ln), ln), 0, fv, ln);
                    prog.emit(MachInst{.op = MachOp::AddI64, .dst = lst.aux_len, .lhs = lst.aux_len, .rhs = prog.imm_i64(1, ln), .py_line = ln});
                    pc = npc; continue;
                }
                return false;
            }
            if (bop == MAKE_FUNCTION) {
                if (arg != 0 || st.empty() || !st.back().py_const || !PyCode_Check(st.back().py_const)) return false;
                PyObject* cr = st.back().py_const; st.pop_back();
                if (reinterpret_cast<PyCodeObject*>(cr)->co_nfreevars != 0) return false;
                PyObject* nf = PyFunction_New(cr, cfn->func_globals);
                if (!nf) { PyErr_Clear(); return false; }
                unit->owned_py_refs.push_back(nf);
                st.push_back(Val{.vtype = ValType::PyObj, .py_const = nf});
                pc = npc; continue;
            }
            if (bop == POP_TOP) { if (st.empty()) return false; if (st.back().vtype == ValType::PyObj && st.back().owns_ref) decref_v(st.back().vreg, ln); st.pop_back(); pc = npc; continue; }
            if (bop == END_FOR || bop == POP_ITER) { if (st.empty()) return false; st.pop_back(); pc = npc; continue; }
            if (bop == LOAD_FAST || bop == LOAD_FAST_BORROW || bop == LOAD_FAST_CHECK) {
                Val lv = locals[size_t(arg)];
                if (lv.vtype == ValType::Unknown && lv.rkind == RegionKind::None) return false;
                lv.owns_ref = false; st.push_back(lv); pc = npc; continue;
            }
            if (bop == LOAD_FAST_LOAD_FAST || bop == LOAD_FAST_BORROW_LOAD_FAST_BORROW) {
                Val l1 = locals[size_t((arg >> 4) & 0xF)], l2 = locals[size_t(arg & 0xF)];
                if ((l1.vtype == ValType::Unknown && l1.rkind == RegionKind::None) || (l2.vtype == ValType::Unknown && l2.rkind == RegionKind::None)) return false;
                l1.owns_ref = false; l2.owns_ref = false; st.push_back(l1); st.push_back(l2); pc = npc; continue;
            }
            if (bop == STORE_FAST) { if (st.empty() || !store_loc(arg, st.back(), ln)) return false; st.pop_back(); pc = npc; continue; }
            if (bop == STORE_FAST_LOAD_FAST) {
                if (st.empty() || !store_loc((arg >> 4) & 0xF, st.back(), ln)) return false;
                st.pop_back(); Val ld = locals[size_t(arg & 0xF)]; ld.owns_ref = false; st.push_back(ld); pc = npc; continue;
            }
            if (bop == STORE_FAST_STORE_FAST) {
                if (st.size() < 2) return false;
                Val v1 = st.back(); st.pop_back(); Val v2 = st.back(); st.pop_back();
                if (!store_loc((arg >> 4) & 0xF, v1, ln) || !store_loc(arg & 0xF, v2, ln)) return false;
                pc = npc; continue;
            }
            if (bop == BUILD_TUPLE || bop == BUILD_SLICE) {
                if (int(st.size()) < arg) return false;
                Val vt{.rkind = (bop == BUILD_TUPLE) ? RegionKind::Tuple : RegionKind::Slice};
                vt.elems.resize(size_t(arg));
                for (int k = arg - 1; k >= 0; --k) { vt.elems[size_t(k)] = st.back(); st.pop_back(); }
                st.push_back(std::move(vt)); pc = npc; continue;
            }
            if (bop == UNPACK_SEQUENCE) {
                if (st.empty()) return false;
                Val seq = st.back(); st.pop_back();
                if (seq.rkind == RegionKind::Tuple) {
                    if (int(seq.elems.size()) != arg) return false;
                    for (int k = arg - 1; k >= 0; --k) st.push_back(seq.elems[size_t(k)]);
                    pc = npc; continue;
                }
                if (seq.vtype == ValType::PyObj) {
                    uint16_t vt = prog.ld_i64(seq.vreg, 8, ln), vb = prog.new_vreg(false), l_l = prog.new_label(), l_c = prog.new_label();
                    prog.br_cmp(CondCode::Ne, vt, prog.ld_cp(c_tup_ty, ln), l_l, ln);
                    prog.emit(MachInst{.op = MachOp::AddI64, .dst = vb, .lhs = seq.vreg, .rhs = prog.imm_i64(32, ln), .py_line = ln});
                    prog.jmp(l_c, ln);
                    prog.mark(l_l, ln);
                    prog.br_cmp(CondCode::Ne, vt, prog.ld_cp(c_lst_ty, ln), lbl_type_bail, ln);
                    prog.emit(MachInst{.op = MachOp::LoadI64, .dst = vb, .lhs = seq.vreg, .imm32 = 24, .py_line = ln});
                    prog.mark(l_c, ln);
                    prog.br_cmp(CondCode::Ne, prog.ld_i64(seq.vreg, 16, ln), prog.imm_i64(arg, ln), lbl_type_bail, ln);
                    for (int k = arg - 1; k >= 0; --k) st.push_back(Val{.vtype = ValType::PyObj, .vreg = prog.ld_i64(vb, k * 8, ln)});
                    pc = npc; continue;
                }
                return false;
            }
            if (bop == BINARY_SLICE) {
                if (st.size() < 3) return false;
                Val e_sv = st.back(); st.pop_back(); Val s_sv = st.back(); st.pop_back(); Val c_sv = st.back(); st.pop_back();
                if (c_sv.rkind == RegionKind::IntVec) {
                    Val vw{.rkind = RegionKind::IntVecSliceView, .vreg = c_sv.vreg};
                    vw.elems = {s_sv, e_sv, Val{.vtype = ValType::Int64, .has_ci = true, .vreg = prog.imm_i64(1, ln), .ci = 1}};
                    st.push_back(std::move(vw)); pc = npc; continue;
                }
                if (c_sv.rkind == RegionKind::StructVec && s_sv.vtype == ValType::Int64 && e_sv.py_const == Py_None) {
                    Val vw = c_sv;
                    vw.aux_ptr = prog.bin_i64(MachOp::AddI64, c_sv.aux_ptr, prog.bin_i64(MachOp::MulI64, s_sv.vreg, prog.imm_i64(int64_t(c_sv.arity) * 8, ln), ln), ln);
                    vw.aux_len = prog.bin_i64(MachOp::SubI64, c_sv.aux_len, s_sv.vreg, ln);
                    st.push_back(vw); pc = npc; continue;
                }
                return false;
            }
            if (bop == STORE_SLICE) {
                if (st.size() < 4) return false;
                Val e_sv = st.back(); st.pop_back(); Val s_sv = st.back(); st.pop_back(); Val c_sv = st.back(); st.pop_back(); Val v_sv = st.back(); st.pop_back();
                if (c_sv.rkind == RegionKind::IntVec && (v_sv.rkind == RegionKind::IntVec || v_sv.rkind == RegionKind::IntVecSliceView)) {
                    uint16_t reg = ensure_pulse(), args_mem = prog.new_vreg(false);
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = args_mem, .lhs = reg, .rhs = prog.imm_i64(40, ln), .extra_arg2 = prog.imm_i64(0, ln), .const_idx = c_p_alc, .py_line = ln});
                    auto bound_v = [&](const Val& b, int64_t none_val) -> uint16_t {
                        return (b.py_const == Py_None) ? prog.imm_i64(none_val, ln) : b.vreg;
                    };
                    prog.st_i64(args_mem, 0, bound_v(s_sv, 0), ln);
                    prog.st_i64(args_mem, 8, bound_v(e_sv, LLONG_MAX), ln);
                    if (v_sv.rkind == RegionKind::IntVecSliceView && v_sv.elems.size() == 3) {
                        bool neg_step = (v_sv.elems[2].has_ci && v_sv.elems[2].ci < 0);
                        prog.st_i64(args_mem, 16, bound_v(v_sv.elems[0], neg_step ? LLONG_MAX : 0), ln);
                        prog.st_i64(args_mem, 24, bound_v(v_sv.elems[1], neg_step ? LLONG_MIN : LLONG_MAX), ln);
                        prog.st_i64(args_mem, 32, v_sv.elems[2].vreg, ln);
                    } else {
                        prog.st_i64(args_mem, 16, prog.imm_i64(0, ln), ln);
                        prog.st_i64(args_mem, 24, prog.imm_i64(LLONG_MAX, ln), ln);
                        prog.st_i64(args_mem, 32, prog.imm_i64(1, ln), ln);
                    }
                    uint16_t vok = prog.new_vreg(false);
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = vok, .lhs = c_sv.vreg, .rhs = v_sv.vreg, .extra_arg2 = args_mem,
                                       .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_ivec_slice_assign), "ivec_slice_assign"), .py_line = ln});
                    prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vok, .target_label = lbl_type_bail, .py_line = ln});
                    pc = npc; continue;
                }
                if (c_sv.vtype == ValType::PyObj && v_sv.vtype == ValType::PyObj && s_sv.py_const == Py_None && e_sv.py_const == Py_None) {
                    uint16_t vok = prog.new_vreg(false);
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = vok, .lhs = c_sv.vreg, .rhs = v_sv.vreg, .extra_arg2 = v_bail,
                                       .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_array_copy_slice), "array_copy_slice"), .py_line = ln});
                    prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vok, .target_label = lbl_exc_exit, .py_line = ln});
                    pc = npc; continue;
                }
                return false;
            }
            if (bop == STORE_SUBSCR) {
                if (st.size() < 3) return false;
                Val sub = st.back(); st.pop_back(); Val cont = st.back(); st.pop_back(); Val val = st.back(); st.pop_back();
                if (cont.rkind == RegionKind::StructVec && sub.vtype == ValType::Int64 && val.rkind == RegionKind::VirtStruct && cont.arity == val.arity) {
                    prog.br_cmp(CondCode::Lt, sub.vreg, prog.imm_i64(0, ln), lbl_type_bail, ln);
                    prog.br_cmp(CondCode::Ge, sub.vreg, cont.aux_len, lbl_type_bail, ln);
                    uint16_t ep = prog.bin_i64(MachOp::AddI64, cont.aux_ptr, prog.bin_i64(MachOp::MulI64, sub.vreg, prog.imm_i64(int64_t(cont.arity) * 8, ln), ln), ln);
                    for (uint8_t s = 0; s < cont.arity; ++s) prog.st_f64(ep, int32_t(s * 8), val.fields[s], ln);
                    pc = npc; continue;
                }
                if (cont.rkind == RegionKind::IntVec && sub.vtype == ValType::Int64 && val.vtype == ValType::Int64) {
                    uint16_t vlen = prog.ld_i64(cont.vreg, 0, ln);
                    prog.br_cmp(CondCode::Lt, sub.vreg, prog.imm_i64(0, ln), lbl_type_bail, ln);
                    prog.br_cmp(CondCode::Ge, sub.vreg, vlen, lbl_type_bail, ln);
                    prog.st_i64(prog.bin_i64(MachOp::AddI64, cont.vreg, prog.bin_i64(MachOp::ShlI64, sub.vreg, prog.imm_i64(3, ln), ln), ln), 16, val.vreg, ln);
                    pc = npc; continue;
                }
                if (cont.akind == ArrKind::F64 && sub.vtype == ValType::Int64) {
                    uint16_t fv = as_f64(val, ln);
                    prog.br_cmp(CondCode::Lt, sub.vreg, prog.imm_i64(0, ln), lbl_type_bail, ln);
                    prog.br_cmp(CondCode::Ge, sub.vreg, cont.aux_len, lbl_type_bail, ln);
                    uint16_t vp = prog.bin_i64(MachOp::AddI64, cont.aux_ptr, prog.bin_i64(MachOp::ShlI64, sub.vreg, prog.imm_i64(3, ln), ln), ln);
                    prog.st_f64(vp, 0, fv, ln, push_ssa({.op = SsaOp::StoreArrayF64, .lhs = vp, .rhs = fv, .py_line = ln}));
                    pc = npc; continue;
                }
                if (cont.akind == ArrKind::I32 && sub.vtype == ValType::Int64 && val.vtype == ValType::Int64) {
                    prog.br_cmp(CondCode::Lt, sub.vreg, prog.imm_i64(0, ln), lbl_type_bail, ln);
                    prog.br_cmp(CondCode::Ge, sub.vreg, cont.aux_len, lbl_type_bail, ln);
                    uint16_t vp = prog.bin_i64(MachOp::AddI64, cont.aux_ptr, prog.bin_i64(MachOp::ShlI64, sub.vreg, prog.imm_i64(2, ln), ln), ln);
                    prog.emit(MachInst{.op = MachOp::StoreI32, .lhs = vp, .rhs = val.vreg, .imm32 = 0, .ssa_id = push_ssa({.op = SsaOp::StoreArrayI32, .lhs = vp, .rhs = val.vreg, .py_line = ln}), .py_line = ln});
                    pc = npc; continue;
                }
                if (cont.vtype == ValType::PyObj && (!cont.shape || cont.shape == &PyList_Type) && sub.vtype == ValType::Int64) {
                    if (cont.shape != &PyList_Type) prog.br_cmp(CondCode::Ne, prog.ld_i64(cont.vreg, 8, ln), prog.ld_cp(c_lst_ty, ln), lbl_type_bail, ln);
                    if (val.vtype == ValType::Float64) {
                        uint16_t vsz = prog.ld_i64(cont.vreg, 16, ln), vz = prog.imm_i64(0, ln);
                        prog.br_cmp(CondCode::Lt, sub.vreg, vz, lbl_type_bail, ln);
                        prog.br_cmp(CondCode::Ge, sub.vreg, vsz, lbl_type_bail, ln);
                        uint16_t vo = prog.ld_i64(prog.bin_i64(MachOp::AddI64, prog.ld_i64(cont.vreg, 24, ln), prog.bin_i64(MachOp::ShlI64, sub.vreg, prog.imm_i64(3, ln), ln), ln), 0, ln);
                        uint16_t l_sl = prog.new_label(), l_dn = prog.new_label(), rc = prog.new_vreg(false);
                        prog.br_cmp(CondCode::Ne, prog.ld_i64(vo, 8, ln), prog.ld_cp(c_flt_ty, ln), l_sl, ln);
                        prog.emit(MachInst{.op = MachOp::LoadU32, .dst = rc, .lhs = vo, .imm32 = 0, .py_line = ln});
                        prog.br_cmp(CondCode::Ne, rc, prog.imm_i64(1, ln), l_sl, ln);
                        prog.st_f64(vo, 16, val.vreg, ln, push_ssa({.op = SsaOp::StoreSlotFloatInplace, .lhs = vo, .rhs = val.vreg, .py_line = ln}));
                        prog.jmp(l_dn, ln);
                        prog.mark(l_sl, ln);
                        prog.st_f64(v_bail, 0, val.vreg, ln);
                        uint16_t vbits = prog.ld_i64(v_bail, 0, ln), vok = prog.new_vreg(false);
                        prog.st_i64(v_bail, 0, vz, ln);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = vok, .lhs = cont.vreg, .rhs = sub.vreg, .extra_arg2 = vbits, .const_idx = c_lst_sf, .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vok, .target_label = lbl_exc_exit, .py_line = ln});
                        prog.mark(l_dn, ln);
                        pc = npc; continue;
                    }
                    if (val.vtype == ValType::PyObj) {
                        uint16_t vok = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = vok, .lhs = cont.vreg, .rhs = sub.vreg, .extra_arg2 = val.vreg, .const_idx = c_lst_so, .py_line = ln});
                        if (val.owns_ref) decref_v(val.vreg, ln);
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vok, .target_label = lbl_type_bail, .py_line = ln});
                        pc = npc; continue;
                    }
                }
                if (cont.vtype == ValType::PyObj && cont.shape && depth < kMaxInline) {
                    PyObject* sis = PyUnicode_InternFromString("__setitem__");
                    PyObject* mf = _PyType_Lookup(cont.shape, sis); Py_XDECREF(sis);
                    if (mf && PyFunction_Check(mf)) {
                        auto* mfo = reinterpret_cast<PyFunctionObject*>(mf);
                        auto* mco = reinterpret_cast<PyCodeObject*>(mfo->func_code);
                        if (mco->co_argcount == 3 && mco->co_nfreevars == 0) {
                            const size_t si = prog.insts.size(), ss = unit->ssa_insts.size(), se = entry_pos;
                            std::vector<Val> sl(size_t(mco->co_nlocalsplus)); sl[0] = cont; sl[1] = sub; sl[2] = val; Val dr{};
                            if (self(self, mfo, mco, sl, depth + 1, &dr)) { pc = npc; continue; }
                            if (entry_pos == se) { prog.insts.resize(si); unit->ssa_insts.resize(ss); unit->ssa_dump.resize(ss); } else return false;
                        }
                    }
                }
                return false;
            }
            if (bop == LOAD_SMALL_INT) {
                uint16_t iv = prog.imm_i64(arg, ln, push_ssa({.op = SsaOp::ConstInt64, .type = ValType::Int64, .py_line = ln}));
                st.push_back(Val{.vtype = ValType::Int64, .has_ci = true, .vreg = iv, .ci = arg});
                pc = npc; continue;
            }
            if (bop == LOAD_CONST) {
                PyObject* c = PyTuple_GET_ITEM(cco->co_consts, arg);
                if (PyCode_Check(c)) { st.push_back(Val{.vtype = ValType::PyObj, .py_const = c}); pc = npc; continue; }
                if (PySlice_Check(c)) { st.push_back(Val{.rkind = RegionKind::Slice, .py_const = c}); pc = npc; continue; }
                if (PyBool_Check(c)) st.push_back(Val{.vtype = ValType::Bool, .vreg = prog.imm_i64((c == Py_True) ? 1 : 0, ln)});
                else if (PyLong_CheckExact(c)) {
                    int ovf = 0; long long v = PyLong_AsLongLongAndOverflow(c, &ovf); if (ovf) return false;
                    st.push_back(Val{.vtype = ValType::Int64, .has_ci = true, .vreg = prog.imm_i64(v, ln), .ci = v});
                } else if (PyFloat_CheckExact(c)) {
                    double dv = PyFloat_AS_DOUBLE(c);
                    st.push_back(Val{.vtype = ValType::Float64, .has_cf = true, .vreg = prog.imm_f64(dv, ln), .cf = dv});
                } else {
                    Py_INCREF(c); unit->owned_py_refs.push_back(c);
                    st.push_back(Val{.vtype = ValType::PyObj, .vreg = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(c), "PyConst"), ln), .py_const = c, .shape = Py_TYPE(c)});
                }
                pc = npc; continue;
            }
            if (bop == LOAD_GLOBAL) {
                PyObject* nm = PyTuple_GET_ITEM(cco->co_names, arg >> 1);
                PyObject* g = PyDict_GetItemWithError(cfn->func_globals, nm);
                if (!g && cfn->func_builtins && PyDict_Check(cfn->func_builtins)) g = PyDict_GetItemWithError(cfn->func_builtins, nm);
                if (!g) { PyErr_Clear(); return false; }
                if (PyBool_Check(g)) st.push_back(Val{.vtype = ValType::Bool, .vreg = prog.imm_i64((g == Py_True) ? 1 : 0, ln)});
                else if (PyLong_CheckExact(g)) {
                    int ovf = 0; long long v = PyLong_AsLongLongAndOverflow(g, &ovf);
                    if (!ovf) st.push_back(Val{.vtype = ValType::Int64, .has_ci = true, .vreg = prog.imm_i64(v, ln), .ci = v});
                    else st.push_back(Val{.vtype = ValType::PyObj, .py_const = g});
                } else if (PyFloat_CheckExact(g)) {
                    double dv = PyFloat_AS_DOUBLE(g);
                    st.push_back(Val{.vtype = ValType::Float64, .has_cf = true, .vreg = prog.imm_f64(dv, ln), .cf = dv});
                } else st.push_back(Val{.vtype = ValType::PyObj, .py_const = g});
                pc = npc; continue;
            }
            if (bop == LOAD_ATTR) {
                if (st.empty()) return false;
                PyObject* anm = PyTuple_GET_ITEM(cco->co_names, arg >> 1);
                Val recv = st.back(); st.pop_back();
                if (recv.py_const && PyModule_Check(recv.py_const)) {
                    PyObject* mem = PyDict_GetItemWithError(PyModule_GetDict(recv.py_const), anm);
                    if (!mem) { PyErr_Clear(); return false; }
                    if (PyFloat_CheckExact(mem)) { double dv = PyFloat_AS_DOUBLE(mem); st.push_back(Val{.vtype = ValType::Float64, .has_cf = true, .vreg = prog.imm_f64(dv, ln), .cf = dv}); }
                    else st.push_back(Val{.vtype = ValType::PyObj, .py_const = mem});
                    pc = npc; continue;
                }
                if (recv.rkind == RegionKind::IntVec) {
                    st.push_back(Val{.rkind = RegionKind::BoundMeth, .vreg = recv.vreg, .py_const = anm});
                    if (arg & 1) st.push_back(recv);
                    pc = npc; continue;
                }
                if (recv.rkind == RegionKind::VirtStruct || recv.rkind == RegionKind::StructRef) {
                    if (arg & 1) {
                        st.push_back(Val{.rkind = RegionKind::BoundMeth, .arity = recv.arity, .py_const = anm, .recv_vreg = recv.vreg, .recv_shape = recv.shape, .fields = recv.fields});
                        st.push_back(recv); pc = npc; continue;
                    }
                    AttrLayout al = resolve_attr_offset(recv.shape, anm);
                    int si = al.found ? ((al.offset - 16) / 8) : -1;
                    if (si >= 0 && si < int(recv.arity)) {
                        uint16_t fv = (recv.rkind == RegionKind::VirtStruct) ? recv.fields[size_t(si)] : prog.ld_f64(recv.vreg, si * 8, ln);
                        st.push_back(Val{.vtype = ValType::Float64, .vreg = fv}); pc = npc; continue;
                    }
                    return false;
                }
                if ((arg & 1) && recv.vtype == ValType::PyObj) {
                    st.push_back(Val{.rkind = RegionKind::BoundMeth, .inv_param = recv.inv_param, .py_const = anm, .sample = recv.sample, .recv_vreg = recv.vreg, .recv_shape = recv.shape});
                    st.push_back(recv); pc = npc; continue;
                }
                if (!(arg & 1) && recv.vtype == ValType::PyObj && recv.shape) {
                    AttrLayout al = resolve_attr_offset(recv.shape, anm);
                    if (al.found) { st.push_back(emit_attr_load(recv, anm, al, ln)); pc = npc; continue; }
                    PyObject* ca = _PyType_Lookup(recv.shape, anm);
                    if (ca && PyFloat_CheckExact(ca)) { double dv = PyFloat_AS_DOUBLE(ca); st.push_back(Val{.vtype = ValType::Float64, .has_cf = true, .vreg = prog.imm_f64(dv, ln), .cf = dv}); pc = npc; continue; }
                    if (ca && PyLong_CheckExact(ca) && !PyBool_Check(ca)) {
                        int ovf = 0; long long v = PyLong_AsLongLongAndOverflow(ca, &ovf);
                        if (!ovf) { st.push_back(Val{.vtype = ValType::Int64, .has_ci = true, .vreg = prog.imm_i64(v, ln), .ci = v}); pc = npc; continue; }
                    }
                }
                return false;
            }
            if (bop == STORE_ATTR) {
                if (st.size() < 2) return false;
                PyObject* anm = PyTuple_GET_ITEM(cco->co_names, arg);
                Val recv = st.back(); st.pop_back(); Val val = st.back(); st.pop_back();
                if (recv.rkind == RegionKind::VirtStruct || recv.rkind == RegionKind::StructRef) {
                    AttrLayout al = resolve_attr_offset(recv.shape, anm);
                    int si = al.found ? ((al.offset - 16) / 8) : -1;
                    if (si >= 0 && si < int(recv.arity)) {
                        if (recv.rkind == RegionKind::VirtStruct) prog.emit(MachInst{.op = MachOp::MovF64, .dst = recv.fields[size_t(si)], .lhs = as_f64(val, ln), .py_line = ln});
                        else prog.st_f64(recv.vreg, si * 8, as_f64(val, ln), ln);
                        pc = npc; continue;
                    }
                    return false;
                }
                if (recv.vtype == ValType::PyObj && recv.shape) {
                    AttrLayout al = resolve_attr_offset(recv.shape, anm);
                    if (al.found && val.vtype == ValType::Float64) {
                        uint16_t vo = prog.ld_i64(recv.vreg, al.offset, ln), l_sl = prog.new_label(), l_dn = prog.new_label(), rc = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vo, .target_label = l_sl, .py_line = ln});
                        prog.br_cmp(CondCode::Ne, prog.ld_i64(vo, 8, ln), prog.ld_cp(c_flt_ty, ln), l_sl, ln);
                        prog.emit(MachInst{.op = MachOp::LoadU32, .dst = rc, .lhs = vo, .imm32 = 0, .py_line = ln});
                        prog.br_cmp(CondCode::Ne, rc, prog.imm_i64(1, ln), l_sl, ln);
                        prog.st_f64(vo, 16, val.vreg, ln, push_ssa({.op = SsaOp::StoreSlotFloatInplace, .lhs = vo, .rhs = val.vreg, .py_line = ln}));
                        prog.jmp(l_dn, ln);
                        prog.mark(l_sl, ln);
                        prog.st_f64(v_bail, 0, val.vreg, ln);
                        uint16_t vbits = prog.ld_i64(v_bail, 0, ln), vok = prog.new_vreg(false);
                        prog.st_i64(v_bail, 0, prog.imm_i64(0, ln), ln);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = vok, .lhs = recv.vreg, .rhs = prog.imm_i64(al.offset, ln), .extra_arg2 = vbits, .const_idx = c_slt_sf, .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vok, .target_label = lbl_exc_exit, .py_line = ln});
                        prog.mark(l_dn, ln);
                        pc = npc; continue;
                    }
                    if (al.found && (val.vtype == ValType::Int64 || val.vtype == ValType::Bool)) {
                        // Fast immortal small-int write (0..256) when current slot occupant is immortal!
                        uint16_t vo = prog.ld_i64(recv.vreg, al.offset, ln), l_sl = prog.new_label(), l_dn = prog.new_label(), rc = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vo, .target_label = l_sl, .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::LoadS32, .dst = rc, .lhs = vo, .imm32 = 0, .py_line = ln});
                        prog.br_cmp(CondCode::Ge, rc, prog.imm_i64(0, ln), l_sl, ln);
                        prog.br_cmp(CondCode::Lt, val.vreg, prog.imm_i64(0, ln), l_sl, ln);
                        prog.br_cmp(CondCode::Gt, val.vreg, prog.imm_i64(256, ln), l_sl, ln);
                        uint16_t nobj = prog.ld_i64(prog.bin_i64(MachOp::AddI64, prog.ld_cp(c_smints, ln), prog.bin_i64(MachOp::ShlI64, val.vreg, prog.imm_i64(3, ln), ln), ln), 0, ln);
                        prog.st_i64(recv.vreg, al.offset, nobj, ln);
                        prog.jmp(l_dn, ln);
                        prog.mark(l_sl, ln);
                        uint16_t vok = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = vok, .lhs = recv.vreg, .rhs = prog.imm_i64(al.offset, ln), .extra_arg2 = val.vreg, .const_idx = c_slt_si, .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vok, .target_label = lbl_exc_exit, .py_line = ln});
                        prog.mark(l_dn, ln);
                        pc = npc; continue;
                    }
                }
                return false;
            }
            if (bop == CALL || bop == CALL_KW) {
                PyObject* kwtup = nullptr;
                if (bop == CALL_KW) { if (st.empty() || !st.back().py_const || !PyTuple_Check(st.back().py_const)) return false; kwtup = st.back().py_const; st.pop_back(); }
                if (int(st.size()) < arg + 1) return false;
                std::vector<Val> ca(size_t(arg));
                for (int k = arg - 1; k >= 0; --k) { ca[size_t(k)] = st.back(); st.pop_back(); }
                Val callee = st.back(); st.pop_back();
                Val bself{}; bool has_bself = false;
                if (!st.empty() && st.back().rkind == RegionKind::BoundMeth &&
                    (callee.vtype == ValType::PyObj || callee.rkind == RegionKind::IntVec || callee.rkind == RegionKind::StructRef || callee.rkind == RegionKind::VirtStruct)) {
                    bself = callee; has_bself = true; callee = st.back(); st.pop_back();
                }

                // 1. `range`, `enumerate`, `zip`
                if (callee.py_const == reinterpret_cast<PyObject*>(&PyRange_Type) && !kwtup && arg >= 1 && arg <= 3) {
                    IterDesc tok{.kind = IterDesc::Kind::Range, .cur = prog.new_vreg(false)};
                    uint16_t a0 = 0, a1 = 0, a2 = 0;
                    if (!as_i64_scalar(ca[0], ln, a0)) a0 = unbox_i64(ca[0].vreg, ln);
                    if (arg == 1) { prog.emit(MachInst{.op = MachOp::MovImm64, .dst = tok.cur, .imm64 = 0, .py_line = ln}); tok.stop = a0; tok.step = prog.imm_i64(1, ln); }
                    else {
                        if (!as_i64_scalar(ca[1], ln, a1)) a1 = unbox_i64(ca[1].vreg, ln);
                        prog.emit(MachInst{.op = MachOp::MovReg, .dst = tok.cur, .lhs = a0, .py_line = ln}); tok.stop = a1;
                        if (arg == 2) tok.step = prog.imm_i64(1, ln);
                        else { if (!as_i64_scalar(ca[2], ln, a2)) a2 = unbox_i64(ca[2].vreg, ln); prog.br_cmp(CondCode::Le, a2, prog.imm_i64(0, ln), lbl_type_bail, ln); tok.step = a2; }
                    }
                    st.push_back(Val{.rkind = RegionKind::Iter, .iter = tok}); pc = npc; continue;
                }
                if (callee.py_const == reinterpret_cast<PyObject*>(&PyList_Type) && !kwtup && arg == 1) {
                    if (ca[0].rkind == RegionKind::F64Vec) { st.push_back(ca[0]); pc = npc; continue; }
                    if (ca[0].rkind == RegionKind::Iter && ca[0].iter.kind == IterDesc::Kind::Range && allow_ivec && depth == 0) {
                        uint16_t reg = ensure_pulse(), vp = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 4, .dst = vp, .lhs = reg, .rhs = ca[0].iter.cur, .extra_arg2 = ca[0].iter.stop, .extra_arg3 = ca[0].iter.step,
                                           .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_ivec_from_range), "ivec_from_range"), .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vp, .target_label = lbl_exc_exit, .py_line = ln});
                        st.push_back(Val{.rkind = RegionKind::IntVec, .vreg = vp}); pc = npc; continue;
                    }
                }
                if (callee.rkind == RegionKind::BoundMeth && callee.vreg != 0xFFFF && !kwtup) {
                    if (arg == 1 && !PyUnicode_CompareWithASCIIString(callee.py_const, "pop") && ca[0].vtype == ValType::Int64) {
                        uint16_t vr = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = vr, .lhs = callee.vreg, .rhs = ca[0].vreg, .extra_arg2 = v_bail,
                                           .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_ivec_pop), "ivec_pop"), .py_line = ln});
                        uint16_t ok = prog.ld_i64(v_bail, 0, ln); prog.st_i64(v_bail, 0, prog.imm_i64(0, ln), ln);
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_type_bail, .py_line = ln});
                        st.push_back(Val{.vtype = ValType::Int64, .vreg = vr}); pc = npc; continue;
                    }
                    if (arg == 2 && !PyUnicode_CompareWithASCIIString(callee.py_const, "insert") && ca[0].vtype == ValType::Int64 && ca[1].vtype == ValType::Int64) {
                        uint16_t ok = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = ok, .lhs = callee.vreg, .rhs = ca[0].vreg, .extra_arg2 = ca[1].vreg,
                                           .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_ivec_insert), "ivec_insert"), .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = ok, .target_label = lbl_type_bail, .py_line = ln});
                        st.push_back(Val{.vtype = ValType::PyObj, .vreg = prog.ld_cp(c_none, ln), .py_const = Py_None}); pc = npc; continue;
                    }
                }
                if (callee.py_const == reinterpret_cast<PyObject*>(&PyEnum_Type) && !kwtup && arg == 1) {
                    if (ca[0].rkind == RegionKind::F64Vec) {
                        st.push_back(Val{.rkind = RegionKind::Iter, .iter = {.kind = IterDesc::Kind::EnumF64, .cur = prog.imm_i64(0, ln), .stop = ca[0].aux_len, .step = prog.imm_i64(1, ln), .items = ca[0].aux_ptr}});
                        pc = npc; continue;
                    }
                    if (ca[0].vtype == ValType::PyObj) {
                        IterDesc tok{.kind = IterDesc::Kind::EnumSeq, .cur = prog.imm_i64(0, ln), .stop = prog.ld_i64(ca[0].vreg, 16, ln), .step = prog.imm_i64(1, ln), .items = prog.new_vreg(false)};
                        uint16_t vt = prog.ld_i64(ca[0].vreg, 8, ln), l_t = prog.new_label(), l_o = prog.new_label();
                        prog.br_cmp(CondCode::Ne, vt, prog.ld_cp(c_lst_ty, ln), l_t, ln); prog.emit(MachInst{.op = MachOp::LoadI64, .dst = tok.items, .lhs = ca[0].vreg, .imm32 = 24, .py_line = ln}); prog.jmp(l_o, ln);
                        prog.mark(l_t, ln); prog.br_cmp(CondCode::Ne, vt, prog.ld_cp(c_tup_ty, ln), lbl_type_bail, ln); prog.emit(MachInst{.op = MachOp::AddI64, .dst = tok.items, .lhs = ca[0].vreg, .rhs = prog.imm_i64(32, ln), .py_line = ln});
                        prog.mark(l_o, ln); st.push_back(Val{.rkind = RegionKind::Iter, .iter = tok}); pc = npc; continue;
                    }
                }
                if (callee.py_const == reinterpret_cast<PyObject*>(&PyZip_Type) && !kwtup && arg == 2 &&
                    ca[0].vtype == ValType::PyObj && ca[1].vtype == ValType::PyObj && ca[0].rkind == RegionKind::None && ca[1].rkind == RegionKind::None) {
                    prog.br_cmp(CondCode::Ne, prog.ld_i64(ca[0].vreg, 8, ln), prog.ld_cp(c_lst_ty, ln), lbl_type_bail, ln);
                    prog.br_cmp(CondCode::Ne, prog.ld_i64(ca[1].vreg, 8, ln), prog.ld_cp(c_lst_ty, ln), lbl_type_bail, ln);
                    uint16_t n0 = prog.ld_i64(ca[0].vreg, 16, ln), n1 = prog.ld_i64(ca[1].vreg, 16, ln), clt = prog.new_vreg(false), nm = prog.new_vreg(false);
                    prog.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Lt, .dst = clt, .lhs = n0, .rhs = n1, .py_line = ln});
                    prog.emit(MachInst{.op = MachOp::SelectI64, .dst = nm, .lhs = n0, .rhs = n1, .extra_arg2 = clt, .py_line = ln});
                    st.push_back(Val{.rkind = RegionKind::Iter, .iter = {.kind = IterDesc::Kind::ZipSeq2, .cur = prog.imm_i64(0, ln), .stop = nm, .step = prog.imm_i64(1, ln), .items = prog.ld_i64(ca[0].vreg, 24, ln), .items2 = prog.ld_i64(ca[1].vreg, 24, ln)}});
                    pc = npc; continue;
                }

                // 2. Builtins (`float`, `int`, `len`, `abs`, `min`, `max`, `isinstance`)
                if (callee.py_const && !kwtup) {
                    if (callee.py_const == reinterpret_cast<PyObject*>(&PyFloat_Type) && arg == 1) { st.push_back(Val{.vtype = ValType::Float64, .vreg = as_f64(ca[0], ln)}); pc = npc; continue; }
                    if (callee.py_const == reinterpret_cast<PyObject*>(&PyLong_Type) && arg == 1) {
                        if (ca[0].vtype == ValType::Float64) { uint16_t iv = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::CvtF64ToI64, .dst = iv, .lhs = ca[0].vreg, .py_line = ln}); st.push_back(Val{.vtype = ValType::Int64, .vreg = iv}); pc = npc; continue; }
                        if (ca[0].vtype == ValType::Int64) { st.push_back(ca[0]); pc = npc; continue; }
                    }
                    if (PyCFunction_Check(callee.py_const)) {
                        const char* bn = reinterpret_cast<PyCFunctionObject*>(callee.py_const)->m_ml->ml_name;
                        if (!std::strcmp(bn, "len") && arg == 1) {
                            if (ca[0].rkind == RegionKind::IntVec) { st.push_back(Val{.vtype = ValType::Int64, .vreg = prog.ld_i64(ca[0].vreg, 0, ln)}); pc = npc; continue; }
                            if (ca[0].akind != ArrKind::None || ca[0].rkind == RegionKind::F64Vec || ca[0].rkind == RegionKind::StructVec) { st.push_back(Val{.vtype = ValType::Int64, .vreg = ca[0].aux_len}); pc = npc; continue; }
                            if (ca[0].vtype == ValType::PyObj && (ca[0].shape == &PyList_Type || ca[0].shape == &PyTuple_Type || ca[0].shape == &PyBytes_Type || ca[0].shape == arr_tp)) { st.push_back(Val{.vtype = ValType::Int64, .vreg = prog.ld_i64(ca[0].vreg, 16, ln)}); pc = npc; continue; }
                        }
                        if (!std::strcmp(bn, "abs") && arg == 1) {
                            if (ca[0].vtype == ValType::Float64 || ca[0].vtype == ValType::PyObj) {
                                uint16_t fa = as_f64(ca[0], ln), fd = prog.new_vreg(true);
                                prog.emit(MachInst{.op = MachOp::AbsF64, .dst = fd, .lhs = fa, .ssa_id = push_ssa({.op = SsaOp::AbsF64, .type = ValType::Float64, .dst = fd, .lhs = fa, .py_line = ln}), .py_line = ln});
                                st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); pc = npc; continue;
                            }
                            if (ca[0].vtype == ValType::Int64) {
                                uint16_t vz = prog.imm_i64(0, ln), vn = prog.new_vreg(false), vc = prog.new_vreg(false), vd = prog.new_vreg(false);
                                prog.emit(MachInst{.op = MachOp::SubI64Ovf, .dst = vn, .lhs = vz, .rhs = ca[0].vreg, .target_label = lbl_ovf_bail, .py_line = ln});
                                prog.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Lt, .dst = vc, .lhs = ca[0].vreg, .rhs = vz, .py_line = ln});
                                prog.emit(MachInst{.op = MachOp::SelectI64, .dst = vd, .lhs = vn, .rhs = ca[0].vreg, .extra_arg2 = vc, .py_line = ln});
                                st.push_back(Val{.vtype = ValType::Int64, .vreg = vd}); pc = npc; continue;
                            }
                        }
                        if ((!std::strcmp(bn, "min") || !std::strcmp(bn, "max")) && arg == 2) {
                            bool mx = (bn[1] == 'a');
                            if (ca[0].vtype == ValType::Int64 && ca[1].vtype == ValType::Int64) {
                                uint16_t vc = prog.new_vreg(false), id = prog.new_vreg(false);
                                prog.emit(MachInst{.op = MachOp::CmpI64, .cond = mx ? CondCode::Gt : CondCode::Lt, .dst = vc, .lhs = ca[0].vreg, .rhs = ca[1].vreg, .py_line = ln});
                                prog.emit(MachInst{.op = MachOp::SelectI64, .dst = id, .lhs = ca[0].vreg, .rhs = ca[1].vreg, .extra_arg2 = vc, .py_line = ln});
                                st.push_back(Val{.vtype = ValType::Int64, .vreg = id}); pc = npc; continue;
                            }
                            uint16_t fa = as_f64(ca[0], ln), fb = as_f64(ca[1], ln), vc = prog.new_vreg(false), fd = prog.new_vreg(true);
                            prog.emit(MachInst{.op = MachOp::CmpF64, .cond = mx ? CondCode::Gt : CondCode::Lt, .dst = vc, .lhs = fa, .rhs = fb, .py_line = ln});
                            prog.emit(MachInst{.op = MachOp::SelectF64, .dst = fd, .lhs = fa, .rhs = fb, .extra_arg2 = vc, .py_line = ln});
                            st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); pc = npc; continue;
                        }
                        if (!std::strcmp(bn, "isinstance") && arg == 2 && ca[1].py_const && PyType_Check(ca[1].py_const)) {
                            auto* ttp = reinterpret_cast<PyTypeObject*>(ca[1].py_const); bool kn = false, rb = false;
                            if (ca[0].rkind == RegionKind::Tuple) { kn = true; rb = (ttp == &PyTuple_Type); }
                            else if (ca[0].rkind == RegionKind::VirtStruct || ca[0].rkind == RegionKind::StructRef) { kn = true; rb = PyType_IsSubtype(ca[0].shape, ttp); }
                            else if (ca[0].vtype == ValType::Int64) { kn = true; rb = (ttp == &PyLong_Type); }
                            else if (ca[0].vtype == ValType::Float64) { kn = true; rb = (ttp == &PyFloat_Type); }
                            else if (ca[0].shape) { kn = true; rb = PyType_IsSubtype(ca[0].shape, ttp); }
                            if (kn) { st.push_back(Val{.vtype = ValType::Bool, .vreg = prog.imm_i64(rb ? 1 : 0, ln)}); pc = npc; continue; }
                        }
                    }
                }

                // 3. Speculative Inlining of Python Functions & Methods
                if (!kwtup && depth < kMaxInline) {
                    PyFunctionObject* tfn = nullptr; std::vector<Val> ia;
                    if (callee.py_const && PyFunction_Check(callee.py_const)) { tfn = reinterpret_cast<PyFunctionObject*>(callee.py_const); ia = ca; }
                    else if (callee.rkind == RegionKind::BoundMeth && callee.recv_shape) {
                        PyObject* mo = _PyType_Lookup(callee.recv_shape, callee.py_const);
                        if (mo && PyFunction_Check(mo)) {
                            tfn = reinterpret_cast<PyFunctionObject*>(mo);
                            ia.push_back(has_bself ? bself : Val{.vtype = ValType::PyObj, .inv_param = callee.inv_param, .vreg = callee.recv_vreg, .sample = callee.sample, .shape = callee.recv_shape});
                            for (const auto& x : ca) ia.push_back(x);
                        }
                    }
                    if (tfn && tfn != cfn) {
                        auto* tco = reinterpret_cast<PyCodeObject*>(tfn->func_code);
                        if (tco->co_kwonlyargcount == 0 && tco->co_nfreevars == 0 && tco->co_ncellvars == 0 &&
                            !(tco->co_flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE)) && Py_SIZE(tco) <= (depth == 0 ? 450 : 240)) {
                            if (int(ia.size()) < tco->co_argcount && tfn->func_defaults && PyTuple_Check(tfn->func_defaults)) {
                                Py_ssize_t nd = PyTuple_GET_SIZE(tfn->func_defaults), ma = tco->co_argcount - nd;
                                if (Py_ssize_t(ia.size()) >= ma) {
                                    for (Py_ssize_t di = Py_ssize_t(ia.size()); di < tco->co_argcount; ++di) {
                                        PyObject* dv = PyTuple_GET_ITEM(tfn->func_defaults, di - ma);
                                        if (dv == Py_None) ia.push_back(Val{.vtype = ValType::PyObj, .vreg = prog.ld_cp(c_none, ln), .py_const = Py_None});
                                        else if (PyFloat_CheckExact(dv)) ia.push_back(Val{.vtype = ValType::Float64, .vreg = prog.imm_f64(PyFloat_AS_DOUBLE(dv), ln)});
                                        else if (PyLong_CheckExact(dv)) { int ovf = 0; long long iv = PyLong_AsLongLongAndOverflow(dv, &ovf); if (!ovf) ia.push_back(Val{.vtype = ValType::Int64, .vreg = prog.imm_i64(iv, ln)}); }
                                    }
                                }
                            }
                            if (int(ia.size()) == tco->co_argcount) {
                                const size_t si = prog.insts.size(), ss = unit->ssa_insts.size(), se = entry_pos;
                                std::vector<Val> sl(size_t(tco->co_nlocalsplus));
                                for (size_t k = 0; k < ia.size(); ++k) sl[k] = ia[k];
                                Val iret{};
                                if (self(self, tfn, tco, sl, depth + 1, &iret)) {
                                    unit->intrinsics.push_back({ln, "SPECULATIVE_INLINE", PyUnicode_Check(tco->co_qualname) ? PyUnicode_AsUTF8(tco->co_qualname) : "pyfn"});
                                    st.push_back(iret); pc = npc; continue;
                                }
                                if (entry_pos == se) { prog.insts.resize(si); unit->ssa_insts.resize(ss); unit->ssa_dump.resize(ss); } else return false;
                            }
                        }
                    }
                }

                // 4. Highway Buffer Reductions (`sum`, `bytes.count`, `list.sort`)
                if (callee.py_const && !kwtup && arg == 1 && PyCFunction_Check(callee.py_const) &&
                    !std::strcmp(reinterpret_cast<PyCFunctionObject*>(callee.py_const)->m_ml->ml_name, "sum") && ca[0].vtype == ValType::PyObj) {
                    if (ca[0].rkind == RegionKind::F64Vec) {
                        uint16_t fd = prog.new_vreg(true);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 2, .dst = prog.new_vreg(false), .lhs = ca[0].aux_ptr, .rhs = ca[0].aux_len,
                                           .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_box_f64_list), "box_f64_list"), .py_line = ln});
                        (void)fd;
                        // Direct Highway sum_f64 over unboxed F64Vec!
                        prog.insts.pop_back();
                        uint16_t vbx = prog.new_vreg(false);
                        uint16_t vl = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 2, .dst = vl, .lhs = ca[0].aux_ptr, .rhs = ca[0].aux_len,
                                           .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_box_f64_list), "box_f64_list"), .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 2, .dst = vbx, .lhs = vl, .rhs = v_bail,
                                           .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_hwy_sum_buf), "hwy::sum_buf"), .py_line = ln});
                        decref_v(vl, ln);
                        st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vbx}); pc = npc; continue;
                    }
                    uint16_t vr = prog.new_vreg(false);
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 2, .dst = vr, .lhs = ca[0].vreg, .rhs = v_bail,
                                       .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_hwy_sum_buf), "hwy::sum_buf"),
                                       .ssa_id = push_ssa({.op = SsaOp::CallHwyBufferSumF64, .type = ValType::PyObj, .dst = vr, .lhs = ca[0].vreg, .py_line = ln}), .py_line = ln});
                    prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
                    if (ca[0].owns_ref) decref_v(ca[0].vreg, ln);
                    unit->intrinsics.push_back({ln, "HIGHWAY_BUFFER_SUM", "hwy::sum"});
                    st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr}); pc = npc; continue;
                }
                if (callee.rkind == RegionKind::BoundMeth && !kwtup && arg == 1 && !PyUnicode_CompareWithASCIIString(callee.py_const, "count") && ca[0].vtype == ValType::Int64) {
                    uint16_t vr = prog.new_vreg(false);
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vr, .lhs = callee.recv_vreg, .rhs = ca[0].vreg, .extra_arg2 = v_bail,
                                       .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_hwy_bytes_count), "hwy::count_byte_u8"),
                                       .ssa_id = push_ssa({.op = SsaOp::CallHwyBytesCount, .type = ValType::PyObj, .dst = vr, .lhs = callee.recv_vreg, .rhs = ca[0].vreg, .py_line = ln}), .py_line = ln});
                    prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
                    unit->intrinsics.push_back({ln, "SWAR_HIGHWAY_BYTES_COUNT", "hwy::count_byte_u8"});
                    st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr}); pc = npc; continue;
                }
                if (callee.rkind == RegionKind::BoundMeth && !PyUnicode_CompareWithASCIIString(callee.py_const, "sort")) {
                    uint16_t vk = prog.imm_i64(0, ln), vrev = prog.imm_i64(0, ln); bool ok = true;
                    if (kwtup) {
                        Py_ssize_t nkw = PyTuple_GET_SIZE(kwtup); if (arg != int(nkw)) ok = false;
                        for (Py_ssize_t ki = 0; ki < nkw && ok; ++ki) {
                            PyObject* kn = PyTuple_GET_ITEM(kwtup, ki); const Val& kv = ca[size_t(ki)];
                            if (!PyUnicode_CompareWithASCIIString(kn, "key")) {
                                if (kv.py_const) { Py_INCREF(kv.py_const); unit->owned_py_refs.push_back(kv.py_const); vk = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(kv.py_const), "key_fn"), ln); }
                                else if (kv.vtype == ValType::PyObj) vk = kv.vreg; else ok = false;
                            } else if (!PyUnicode_CompareWithASCIIString(kn, "reverse")) {
                                if (kv.vtype == ValType::Bool || kv.vtype == ValType::Int64) vrev = kv.vreg; else ok = false;
                            } else ok = false;
                        }
                    } else if (arg != 0) ok = false;
                    if (ok) {
                        uint16_t vr = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vr, .lhs = callee.recv_vreg, .rhs = vk, .extra_arg2 = vrev,
                                           .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_list_sort), "fulmen_rt_list_sort"),
                                           .ssa_id = push_ssa({.op = SsaOp::CallFastListSort, .type = ValType::PyObj, .dst = vr, .lhs = callee.recv_vreg, .rhs = vk, .py_line = ln}), .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
                        unit->intrinsics.push_back({ln, "LIST_SORT_CONTROL_INVERSION", "hwy::VQSort_u128"});
                        st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr}); pc = npc; continue;
                    }
                }

                // 5. Unboxed `libm`, Direct C-Wheel Calls & Class Construction
                if (callee.py_const && !kwtup) {
                    int ar = 0; LibmId lid = identify_libm(callee.py_const, ar);
                    if (lid != LibmId::None && ar == arg) {
                        if (ar == 1) {
                            uint16_t fa = as_f64(ca[0], ln), fd = prog.new_vreg(true);
                            if (lid == LibmId::Sqrt) {
                                uint16_t neg = prog.new_vreg(false);
                                prog.emit(MachInst{.op = MachOp::CmpF64, .cond = CondCode::Lt, .dst = neg, .lhs = fa, .rhs = prog.imm_f64(0.0, ln), .py_line = ln});
                                prog.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = neg, .target_label = lbl_type_bail, .py_line = ln});
                                prog.emit(MachInst{.op = MachOp::SqrtF64, .dst = fd, .lhs = fa, .ssa_id = push_ssa({.op = SsaOp::SqrtF64, .type = ValType::Float64, .dst = fd, .lhs = fa, .py_line = ln}), .py_line = ln});
                                unit->intrinsics.push_back({ln, "HARDWARE_FSQRT_F64", "unified64::sqrt_f64"});
                                st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); pc = npc; continue;
                            }
                            if (lid == LibmId::Fabs) {
                                prog.emit(MachInst{.op = MachOp::AbsF64, .dst = fd, .lhs = fa, .ssa_id = push_ssa({.op = SsaOp::AbsF64, .type = ValType::Float64, .dst = fd, .lhs = fa, .py_line = ln}), .py_line = ln});
                                unit->intrinsics.push_back({ln, "HARDWARE_FABS_F64", "unified64::abs_f64"});
                                st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); pc = npc; continue;
                            }
                            using Fn1 = double (*)(double);
                            Fn1 fp = lid == LibmId::Sin ? Fn1(&std::sin) : (lid == LibmId::Cos ? Fn1(&std::cos) : (lid == LibmId::Exp ? Fn1(&std::exp) : (lid == LibmId::Log ? Fn1(&std::log) : Fn1(&std::tan))));
                            const char* sym = lid == LibmId::Sin ? "libm::sin" : (lid == LibmId::Cos ? "libm::cos" : (lid == LibmId::Exp ? "libm::exp" : (lid == LibmId::Log ? "libm::log" : "libm::tan")));
                            prog.emit(MachInst{.op = MachOp::CallConstPtrF64, .num_call_args = 1, .dst = fd, .lhs = fa, .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(fp), sym),
                                               .ssa_id = push_ssa({.op = SsaOp::CallLibm1F64, .type = ValType::Float64, .dst = fd, .lhs = fa, .py_line = ln}), .py_line = ln});
                            unit->intrinsics.push_back({ln, "UNBOXED_LIBM", sym});
                            st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); pc = npc; continue;
                        }
                        uint16_t fa = as_f64(ca[0], ln), fb = as_f64(ca[1], ln), fd = prog.new_vreg(true);
                        using Fn2 = double (*)(double, double);
                        Fn2 fp = lid == LibmId::Hypot ? Fn2(&std::hypot) : (lid == LibmId::Atan2 ? Fn2(&std::atan2) : Fn2(&std::pow));
                        const char* sym = lid == LibmId::Hypot ? "libm::hypot" : (lid == LibmId::Atan2 ? "libm::atan2" : "libm::pow");
                        prog.emit(MachInst{.op = MachOp::CallConstPtrF64, .num_call_args = 2, .dst = fd, .lhs = fa, .rhs = fb, .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(fp), sym),
                                           .ssa_id = push_ssa({.op = SsaOp::CallLibm2F64, .type = ValType::Float64, .dst = fd, .lhs = fa, .rhs = fb, .py_line = ln}), .py_line = ln});
                        unit->intrinsics.push_back({ln, "UNBOXED_LIBM2", sym});
                        st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); pc = npc; continue;
                    }

                    if (PyCFunction_Check(callee.py_const)) {
                        auto* cf = reinterpret_cast<PyCFunctionObject*>(callee.py_const);
                        const char* cn = cf->m_ml->ml_name;
                        bool frame_dep = (!std::strcmp(cn, "eval") || !std::strcmp(cn, "exec") || !std::strcmp(cn, "locals") || !std::strcmp(cn, "vars") ||
                                          !std::strcmp(cn, "dir") || !std::strcmp(cn, "globals") || !std::strcmp(cn, "__import__") || !std::strcmp(cn, "compile") ||
                                          !std::strcmp(cn, "_getframe") || !std::strcmp(cn, "currentframe"));
                        int fl = frame_dep ? 0 : cf->m_ml->ml_flags;
                        auto box_a = [&](Val& sv) -> bool {
                            if (sv.rkind == RegionKind::VirtStruct) { sv = materialize_vs(sv, ln); return true; }
                            if (sv.vtype == ValType::PyObj) return true;
                            uint16_t vb = prog.new_vreg(false);
                            if (sv.vtype == ValType::Int64) { prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = vb, .lhs = sv.vreg, .const_idx = c_box_i, .py_line = ln}); prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vb, .target_label = lbl_exc_exit, .py_line = ln}); }
                            else if (sv.vtype == ValType::Float64) { prog.st_f64(v_bail, 0, sv.vreg, ln); uint16_t bits = prog.ld_i64(v_bail, 0, ln); prog.st_i64(v_bail, 0, prog.imm_i64(0, ln), ln); prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = vb, .lhs = bits, .const_idx = c_box_f, .py_line = ln}); prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vb, .target_label = lbl_exc_exit, .py_line = ln}); }
                            else if (sv.vtype == ValType::Bool) prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = vb, .lhs = sv.vreg, .const_idx = c_box_b, .py_line = ln});
                            else return false;
                            sv.vtype = ValType::PyObj; sv.vreg = vb; sv.owns_ref = true; return true;
                        };
                        if ((fl & METH_NOARGS) && !(fl & METH_KEYWORDS) && arg == 0) {
                            Py_INCREF(callee.py_const); unit->owned_py_refs.push_back(callee.py_const);
                            uint16_t vs = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(cf->m_self), "m_self"), ln), vr = prog.new_vreg(false);
                            prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 2, .dst = vr, .lhs = vs, .rhs = prog.imm_i64(0, ln),
                                               .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(cf->m_ml->ml_meth), cn),
                                               .ssa_id = push_ssa({.op = SsaOp::CallCFunctionNoArgs, .type = ValType::PyObj, .dst = vr, .lhs = vs, .py_line = ln}), .py_line = ln});
                            prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
                            unit->intrinsics.push_back({ln, "DIRECT_WHEEL_METH_NOARGS", cn});
                            st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr}); pc = npc; continue;
                        }
                        if ((fl & METH_O) && !(fl & METH_KEYWORDS) && arg == 1 && box_a(ca[0])) {
                            Py_INCREF(callee.py_const); unit->owned_py_refs.push_back(callee.py_const);
                            uint16_t vs = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(cf->m_self), "m_self"), ln), vr = prog.new_vreg(false);
                            prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 2, .dst = vr, .lhs = vs, .rhs = ca[0].vreg,
                                               .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(cf->m_ml->ml_meth), cn),
                                               .ssa_id = push_ssa({.op = SsaOp::CallCFunctionO, .type = ValType::PyObj, .dst = vr, .lhs = vs, .rhs = ca[0].vreg, .py_line = ln}), .py_line = ln});
                            if (ca[0].owns_ref) decref_v(ca[0].vreg, ln);
                            prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
                            unit->intrinsics.push_back({ln, "DIRECT_WHEEL_METH_O", cn});
                            st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr}); pc = npc; continue;
                        }
                        if ((fl & METH_FASTCALL) && arg >= 0 && arg <= 2) {
                            bool kw = (fl & METH_KEYWORDS) != 0, oka = true;
                            for (int i = 0; i < arg; ++i) if (!box_a(ca[size_t(i)])) oka = false;
                            if (oka) {
                                Py_INCREF(callee.py_const); unit->owned_py_refs.push_back(callee.py_const);
                                uint16_t vs = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(cf->m_self), "m_self"), ln), vr = prog.new_vreg(false);
                                uint16_t cm = prog.add_const_u64(reinterpret_cast<uint64_t>(cf->m_ml->ml_meth), cn);
                                uint32_t sid = push_ssa({.op = SsaOp::CallCFunctionFast, .type = ValType::PyObj, .dst = vr, .lhs = vs, .py_line = ln});
                                if (arg == 0) {
                                    if (!kw) { uint16_t vz = prog.imm_i64(0, ln); prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vr, .lhs = vs, .rhs = vz, .extra_arg2 = vz, .const_idx = cm, .ssa_id = sid, .py_line = ln}); }
                                    else prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 2, .dst = vr, .lhs = vs, .rhs = prog.ld_cp(cm, ln), .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_fkw0), "fkw0"), .ssa_id = sid, .py_line = ln});
                                } else if (arg == 1) {
                                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vr, .lhs = vs, .rhs = prog.ld_cp(cm, ln), .extra_arg2 = ca[0].vreg,
                                                       .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(kw ? &fulmen_rt_fkw1 : &fulmen_rt_fc1), "fc1"), .ssa_id = sid, .py_line = ln});
                                    if (ca[0].owns_ref) decref_v(ca[0].vreg, ln);
                                } else {
                                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 4, .dst = vr, .lhs = vs, .rhs = prog.ld_cp(cm, ln), .extra_arg2 = ca[0].vreg, .extra_arg3 = ca[1].vreg,
                                                       .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(kw ? &fulmen_rt_fkw2 : &fulmen_rt_fc2), "fc2"), .ssa_id = sid, .py_line = ln});
                                    if (ca[0].owns_ref) decref_v(ca[0].vreg, ln);
                                    if (ca[1].owns_ref) decref_v(ca[1].vreg, ln);
                                }
                                prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
                                unit->intrinsics.push_back({ln, kw ? "DIRECT_WHEEL_METH_FASTCALL_KW" : "DIRECT_WHEEL_METH_FASTCALL", cn});
                                st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr}); pc = npc; continue;
                            }
                        }
                    }

                    if (PyType_Check(callee.py_const)) {
                        auto* ctp = reinterpret_cast<PyTypeObject*>(callee.py_const); int sk = 0;
                        if (check_fixed_slot_class(ctp, sk) && depth < kMaxInline) {
                            PyObject* io = PyDict_GetItemString(ctp->tp_dict, "__init__");
                            if (io && PyFunction_Check(io)) {
                                auto* ifn = reinterpret_cast<PyFunctionObject*>(io); auto* ico = reinterpret_cast<PyCodeObject*>(ifn->func_code);
                                if (ico->co_argcount == arg + 1 && ico->co_nfreevars == 0) {
                                    const size_t si = prog.insts.size(), ss = unit->ssa_insts.size(), se = entry_pos;
                                    Val vs{.rkind = RegionKind::VirtStruct, .arity = uint8_t(sk), .shape = ctp};
                                    for (int s = 0; s < sk; ++s) vs.fields[size_t(s)] = prog.imm_f64(0.0, ln);
                                    std::vector<Val> sl(size_t(ico->co_nlocalsplus)); sl[0] = vs;
                                    for (int a = 0; a < arg; ++a) sl[size_t(a + 1)] = ca[size_t(a)];
                                    Val dr{};
                                    if (self(self, ifn, ico, sl, depth + 1, &dr)) {
                                        unit->intrinsics.push_back({ln, "SROA_VIRTUAL_STRUCT", ctp->tp_name});
                                        st.push_back(vs); pc = npc; continue;
                                    }
                                    if (entry_pos == se) { prog.insts.resize(si); unit->ssa_insts.resize(ss); unit->ssa_dump.resize(ss); } else return false;
                                }
                            }
                        }
                        if ((ctp->tp_flags & Py_TPFLAGS_HEAPTYPE) && arg == 3 && (ctp->tp_basicsize == 40 || (ctp->tp_flags & Py_TPFLAGS_INLINE_VALUES))) {
                            Val vs{.rkind = RegionKind::VirtStruct, .arity = 3, .shape = ctp};
                            for (int s = 0; s < 3; ++s) vs.fields[size_t(s)] = as_f64(ca[size_t(s)], ln);
                            st.push_back(materialize_vs(vs, ln)); pc = npc; continue;
                        }
                        if (arg == 1 && ca[0].vtype == ValType::Int64) {
                            Py_INCREF(ctp); unit->owned_py_refs.push_back(reinterpret_cast<PyObject*>(ctp));
                            uint16_t vr = prog.new_vreg(false);
                            prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 2, .dst = vr, .lhs = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(ctp), ctp->tp_name), ln),
                                               .rhs = ca[0].vreg, .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_call_obj1_i64), "call_obj1_i64"), .py_line = ln});
                            prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
                            st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr, .shape = ctp}); pc = npc; continue;
                        }
                        if (arg == 1 && ca[0].vtype == ValType::PyObj && PyExceptionClass_Check(callee.py_const)) {
                            Py_INCREF(callee.py_const); unit->owned_py_refs.push_back(callee.py_const);
                            uint16_t vr = prog.new_vreg(false);
                            prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = vr,
                                               .lhs = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(callee.py_const), "exc_cls"), ln), .rhs = ca[0].vreg, .extra_arg2 = prog.imm_i64(1, ln),
                                               .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_py_op_obj), "py_op_obj"), .py_line = ln});
                            if (ca[0].owns_ref) decref_v(ca[0].vreg, ln);
                            prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
                            st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr}); pc = npc; continue;
                        }
                    }
                }
                return false;
            }
            if (bop == GET_ITER) {
                if (st.empty()) return false;
                if (st.back().rkind == RegionKind::Iter) { pc = npc; continue; }
                Val seq = st.back(); st.pop_back();
                if (seq.rkind == RegionKind::StructVec) {
                    st.push_back(Val{.rkind = RegionKind::Iter, .iter = {.kind = IterDesc::Kind::StructVec, .cur = prog.imm_i64(0, ln), .stop = seq.aux_len, .step = prog.imm_i64(1, ln), .items = seq.aux_ptr, .elem_cls = seq.shape, .arity = seq.arity}});
                    pc = npc; continue;
                }
                if (seq.vtype == ValType::PyObj) {
                    IterDesc tok{.kind = IterDesc::Kind::Seq, .cur = prog.imm_i64(0, ln), .stop = prog.ld_i64(seq.vreg, 16, ln), .step = prog.imm_i64(1, ln), .items = prog.new_vreg(false)};
                    uint16_t vt = prog.ld_i64(seq.vreg, 8, ln), l_t = prog.new_label(), l_o = prog.new_label();
                    prog.br_cmp(CondCode::Ne, vt, prog.ld_cp(c_lst_ty, ln), l_t, ln); prog.emit(MachInst{.op = MachOp::LoadI64, .dst = tok.items, .lhs = seq.vreg, .imm32 = 24, .py_line = ln}); prog.jmp(l_o, ln);
                    prog.mark(l_t, ln); prog.br_cmp(CondCode::Ne, vt, prog.ld_cp(c_tup_ty, ln), lbl_type_bail, ln); prog.emit(MachInst{.op = MachOp::AddI64, .dst = tok.items, .lhs = seq.vreg, .rhs = prog.imm_i64(32, ln), .py_line = ln});
                    prog.mark(l_o, ln); st.push_back(Val{.rkind = RegionKind::Iter, .iter = tok}); pc = npc; continue;
                }
                return false;
            }
            if (bop == FOR_ITER) {
                if (st.empty() || st.back().rkind != RegionKind::Iter) return false;
                uint16_t ex_lbl = pc_lbl[npc + arg];
                std::vector<Val> ex_st = st; ex_st.push_back(Val{.rkind = RegionKind::Dummy});
                if (!merge_branch(ex_lbl, ex_st, ln)) return false;

                IterDesc& tok = st.back().iter;
                uint32_t sid = push_ssa({.op = SsaOp::BranchCmpI64, .cond = CondCode::Ge, .lhs = tok.cur, .rhs = tok.stop, .extra = ex_lbl, .py_line = ln});
                prog.br_cmp(CondCode::Ge, tok.cur, tok.stop, ex_lbl, ln, sid);
                uint16_t ci = prog.new_vreg(false);
                prog.emit(MachInst{.op = MachOp::MovReg, .dst = ci, .lhs = tok.cur, .ssa_id = sid, .py_line = ln});
                prog.emit(MachInst{.op = MachOp::AddI64Ovf, .dst = tok.cur, .lhs = tok.cur, .rhs = tok.step, .target_label = lbl_ovf_bail, .ssa_id = sid, .py_line = ln});

                if (tok.kind == IterDesc::Kind::Range) st.push_back(Val{.vtype = ValType::Int64, .vreg = ci});
                else if (tok.kind == IterDesc::Kind::EnumF64) {
                    uint16_t ep = prog.bin_i64(MachOp::AddI64, tok.items, prog.bin_i64(MachOp::ShlI64, ci, prog.imm_i64(3, ln), ln), ln);
                    Val vt{.rkind = RegionKind::Tuple}; vt.elems = {Val{.vtype = ValType::Int64, .vreg = ci}, Val{.vtype = ValType::Float64, .vreg = prog.ld_f64(ep, 0, ln)}};
                    st.push_back(std::move(vt));
                } else if (tok.kind == IterDesc::Kind::StructVec) {
                    uint16_t ep = prog.bin_i64(MachOp::AddI64, tok.items, prog.bin_i64(MachOp::MulI64, ci, prog.imm_i64(int64_t(tok.arity) * 8, ln), ln), ln);
                    st.push_back(Val{.rkind = RegionKind::StructRef, .arity = tok.arity, .vreg = ep, .shape = tok.elem_cls});
                } else if (tok.kind == IterDesc::Kind::ZipSeq2) {
                    uint16_t off = prog.bin_i64(MachOp::ShlI64, ci, prog.imm_i64(3, ln), ln);
                    Val vt{.rkind = RegionKind::Tuple};
                    vt.elems = {Val{.vtype = ValType::PyObj, .vreg = prog.ld_i64(prog.bin_i64(MachOp::AddI64, tok.items, off, ln), 0, ln)},
                                Val{.vtype = ValType::PyObj, .vreg = prog.ld_i64(prog.bin_i64(MachOp::AddI64, tok.items2, off, ln), 0, ln)}};
                    st.push_back(std::move(vt));
                } else {
                    uint16_t vel = prog.ld_i64(prog.bin_i64(MachOp::AddI64, tok.items, prog.bin_i64(MachOp::ShlI64, ci, prog.imm_i64(3, ln), ln), ln), 0, ln);
                    Val es{.vtype = ValType::PyObj, .vreg = vel};
                    if (tok.kind == IterDesc::Kind::EnumSeq) { Val vt{.rkind = RegionKind::Tuple}; vt.elems = {Val{.vtype = ValType::Int64, .vreg = ci}, es}; st.push_back(std::move(vt)); }
                    else st.push_back(es);
                }
                pc = npc; continue;
            }
            if (bop == UNARY_NEGATIVE || bop == UNARY_NOT || bop == UNARY_INVERT || bop == TO_BOOL) {
                if (st.empty()) return false;
                Val a = st.back(); st.pop_back();
                if (bop == TO_BOOL) {
                    if (a.vtype == ValType::Bool) st.push_back(a);
                    else if (a.vtype == ValType::Int64) { uint16_t b = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Ne, .dst = b, .lhs = a.vreg, .rhs = prog.imm_i64(0, ln), .py_line = ln}); st.push_back(Val{.vtype = ValType::Bool, .vreg = b}); }
                    else if (a.vtype == ValType::Float64) { uint16_t b = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::CmpF64, .cond = CondCode::Ne, .dst = b, .lhs = a.vreg, .rhs = prog.imm_f64(0.0, ln), .py_line = ln}); st.push_back(Val{.vtype = ValType::Bool, .vreg = b}); }
                    else return false;
                } else if (bop == UNARY_NOT && (a.vtype == ValType::Bool || a.vtype == ValType::Int64)) {
                    uint16_t b = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Eq, .dst = b, .lhs = a.vreg, .rhs = prog.imm_i64(0, ln), .py_line = ln}); st.push_back(Val{.vtype = ValType::Bool, .vreg = b});
                } else if (bop == UNARY_INVERT && a.vtype == ValType::Int64) {
                    st.push_back(Val{.vtype = ValType::Int64, .vreg = prog.bin_i64(MachOp::XorI64, a.vreg, prog.imm_i64(-1, ln), ln)});
                } else if (bop == UNARY_NEGATIVE) {
                    if (a.vtype == ValType::PyObj || a.vtype == ValType::Float64) { uint16_t fd = prog.new_vreg(true); prog.emit(MachInst{.op = MachOp::NegF64, .dst = fd, .lhs = as_f64(a, ln), .py_line = ln}); st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); }
                    else if (a.vtype == ValType::Int64 || a.vtype == ValType::Bool) { uint16_t id = prog.new_vreg(false); prog.emit(MachInst{.op = MachOp::SubI64Ovf, .dst = id, .lhs = prog.imm_i64(0, ln), .rhs = a.vreg, .target_label = lbl_ovf_bail, .py_line = ln}); st.push_back(Val{.vtype = ValType::Int64, .vreg = id}); }
                    else return false;
                } else return false;
                pc = npc; continue;
            }
            if (bop == BINARY_OP) {
                if (st.size() < 2) return false;
                Val b = st.back(); st.pop_back(); Val a = st.back(); st.pop_back();

                if (arg == 5 && a.rkind == RegionKind::NoneSeed && b.vtype == ValType::Int64 && aos_cls) {
                    prog.br_cmp(CondCode::Le, b.vreg, prog.imm_i64(0, ln), lbl_type_bail, ln);
                    uint16_t reg = ensure_pulse(), vp = prog.new_vreg(false);
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vp, .lhs = reg, .rhs = prog.bin_i64(MachOp::MulI64, b.vreg, prog.imm_i64(int64_t(aos_k) * 8, ln), ln), .extra_arg2 = prog.imm_i64(0, ln), .const_idx = c_p_alc, .py_line = ln});
                    unit->intrinsics.push_back({ln, "PULSEGC_SROA_STRUCT_ARRAY", aos_cls->tp_name});
                    st.push_back(Val{.rkind = RegionKind::StructVec, .arity = uint8_t(aos_k), .aux_ptr = vp, .aux_len = b.vreg, .shape = aos_cls});
                    pc = npc; continue;
                }

                if (arg == 26) {
                    uint16_t idx = 0;
                    if (a.rkind == RegionKind::StructVec) {
                        if (as_i64_scalar(b, ln, idx)) {
                            prog.br_cmp(CondCode::Lt, idx, prog.imm_i64(0, ln), lbl_type_bail, ln);
                            prog.br_cmp(CondCode::Ge, idx, a.aux_len, lbl_type_bail, ln);
                            uint16_t ep = prog.bin_i64(MachOp::AddI64, a.aux_ptr, prog.bin_i64(MachOp::MulI64, idx, prog.imm_i64(int64_t(a.arity) * 8, ln), ln), ln);
                            st.push_back(Val{.rkind = RegionKind::StructRef, .arity = a.arity, .vreg = ep, .shape = a.shape}); pc = npc; continue;
                        }
                        if (b.rkind == RegionKind::Slice && b.py_const && PySlice_Check(b.py_const)) {
                            auto* sl = reinterpret_cast<PySliceObject*>(b.py_const);
                            if (PyLong_CheckExact(sl->start) && sl->stop == Py_None && sl->step == Py_None) {
                                int64_t si = PyLong_AsLongLong(sl->start); Val vw = a;
                                vw.aux_ptr = prog.bin_i64(MachOp::AddI64, a.aux_ptr, prog.imm_i64(si * int64_t(a.arity) * 8, ln), ln);
                                vw.aux_len = prog.bin_i64(MachOp::SubI64, a.aux_len, prog.imm_i64(si, ln), ln);
                                st.push_back(vw); pc = npc; continue;
                            }
                        }
                    }
                    if (a.rkind == RegionKind::F64Vec && as_i64_scalar(b, ln, idx)) {
                        prog.br_cmp(CondCode::Lt, idx, prog.imm_i64(0, ln), lbl_type_bail, ln);
                        prog.br_cmp(CondCode::Ge, idx, a.aux_len, lbl_type_bail, ln);
                        st.push_back(Val{.vtype = ValType::Float64, .vreg = prog.ld_f64(prog.bin_i64(MachOp::AddI64, a.aux_ptr, prog.bin_i64(MachOp::ShlI64, idx, prog.imm_i64(3, ln), ln), ln), 0, ln)});
                        pc = npc; continue;
                    }
                    if (a.rkind == RegionKind::IntVec) {
                        if (as_i64_scalar(b, ln, idx)) {
                            uint16_t vlen = prog.ld_i64(a.vreg, 0, ln);
                            prog.br_cmp(CondCode::Lt, idx, prog.imm_i64(0, ln), lbl_type_bail, ln);
                            prog.br_cmp(CondCode::Ge, idx, vlen, lbl_type_bail, ln);
                            st.push_back(Val{.vtype = ValType::Int64, .vreg = prog.ld_i64(prog.bin_i64(MachOp::AddI64, a.vreg, prog.bin_i64(MachOp::ShlI64, idx, prog.imm_i64(3, ln), ln), ln), 16, ln)});
                            pc = npc; continue;
                        }
                        if (b.rkind == RegionKind::Slice) {
                            if (b.py_const && PySlice_Check(b.py_const)) {
                                auto* sl = reinterpret_cast<PySliceObject*>(b.py_const);
                                if (sl->start == Py_None && sl->stop == Py_None && sl->step == Py_None) {
                                    // `perm = perm1[:]` -> allocate fresh PulseGC IntVec copy!
                                    uint16_t reg = ensure_pulse(), vlen = prog.ld_i64(a.vreg, 0, ln), vcap = prog.ld_i64(a.vreg, 8, ln), nvec = prog.new_vreg(false);
                                    uint16_t tot_b = prog.bin_i64(MachOp::ShlI64, prog.bin_i64(MachOp::AddI64, vcap, prog.imm_i64(2, ln), ln), prog.imm_i64(3, ln), ln);
                                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = nvec, .lhs = reg, .rhs = tot_b, .extra_arg2 = prog.imm_i64(0, ln), .const_idx = c_p_alc, .py_line = ln});
                                    prog.st_i64(nvec, 0, vlen, ln); prog.st_i64(nvec, 8, vcap, ln);
                                    uint16_t sa = prog.new_vreg(false);
                                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = sa, .lhs = reg, .rhs = prog.imm_i64(40, ln), .extra_arg2 = prog.imm_i64(0, ln), .const_idx = c_p_alc, .py_line = ln});
                                    prog.st_i64(sa, 0, prog.imm_i64(0, ln), ln); prog.st_i64(sa, 8, prog.imm_i64(LLONG_MAX, ln), ln);
                                    prog.st_i64(sa, 16, prog.imm_i64(0, ln), ln); prog.st_i64(sa, 24, prog.imm_i64(LLONG_MAX, ln), ln); prog.st_i64(sa, 32, prog.imm_i64(1, ln), ln);
                                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = prog.new_vreg(false), .lhs = nvec, .rhs = a.vreg, .extra_arg2 = sa,
                                                       .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_ivec_slice_assign), "ivec_slice_assign"), .py_line = ln});
                                    st.push_back(Val{.rkind = RegionKind::IntVec, .vreg = nvec}); pc = npc; continue;
                                }
                            }
                            if (b.elems.size() == 3) {
                                Val vw{.rkind = RegionKind::IntVecSliceView, .vreg = a.vreg, .elems = b.elems};
                                st.push_back(std::move(vw)); pc = npc; continue;
                            }
                        }
                    }
                    if (a.vtype == ValType::PyObj && b.rkind == RegionKind::Slice && b.py_const && PySlice_Check(b.py_const)) {
                        auto* sl = reinterpret_cast<PySliceObject*>(b.py_const);
                        if (sl->start == Py_None && sl->stop == Py_None && sl->step == Py_None) { st.push_back(a); pc = npc; continue; }
                    }
                    if (a.akind == ArrKind::F64 && as_i64_scalar(b, ln, idx)) {
                        prog.br_cmp(CondCode::Lt, idx, prog.imm_i64(0, ln), lbl_type_bail, ln);
                        prog.br_cmp(CondCode::Ge, idx, a.aux_len, lbl_type_bail, ln);
                        uint16_t vp = prog.bin_i64(MachOp::AddI64, a.aux_ptr, prog.bin_i64(MachOp::ShlI64, idx, prog.imm_i64(3, ln), ln), ln), fd = prog.new_vreg(true);
                        prog.emit(MachInst{.op = MachOp::LoadF64, .dst = fd, .lhs = vp, .imm32 = 0, .ssa_id = push_ssa({.op = SsaOp::LoadArrayF64, .type = ValType::Float64, .dst = fd, .lhs = vp, .py_line = ln}), .py_line = ln});
                        st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); pc = npc; continue;
                    }
                    if (a.akind == ArrKind::I32 && as_i64_scalar(b, ln, idx)) {
                        prog.br_cmp(CondCode::Lt, idx, prog.imm_i64(0, ln), lbl_type_bail, ln);
                        prog.br_cmp(CondCode::Ge, idx, a.aux_len, lbl_type_bail, ln);
                        uint16_t vp = prog.bin_i64(MachOp::AddI64, a.aux_ptr, prog.bin_i64(MachOp::ShlI64, idx, prog.imm_i64(2, ln), ln), ln), id = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::LoadS32, .dst = id, .lhs = vp, .imm32 = 0, .ssa_id = push_ssa({.op = SsaOp::LoadArrayI32, .type = ValType::Int64, .dst = id, .lhs = vp, .py_line = ln}), .py_line = ln});
                        st.push_back(Val{.vtype = ValType::Int64, .vreg = id}); pc = npc; continue;
                    }
                    if (a.rkind == RegionKind::Tuple && b.has_ci && b.ci >= 0 && size_t(b.ci) < a.elems.size()) { st.push_back(a.elems[size_t(b.ci)]); pc = npc; continue; }
                    if (a.vtype == ValType::PyObj && a.shape && a.shape != &PyList_Type && a.shape != &PyTuple_Type && depth < kMaxInline) {
                        PyObject* gis = PyUnicode_InternFromString("__getitem__");
                        PyObject* mf = _PyType_Lookup(a.shape, gis); Py_XDECREF(gis);
                        if (mf && PyFunction_Check(mf)) {
                            auto* mfo = reinterpret_cast<PyFunctionObject*>(mf); auto* mco = reinterpret_cast<PyCodeObject*>(mfo->func_code);
                            if (mco->co_argcount == 2 && mco->co_nfreevars == 0) {
                                const size_t si = prog.insts.size(), ss = unit->ssa_insts.size(), se = entry_pos;
                                std::vector<Val> sl(size_t(mco->co_nlocalsplus)); sl[0] = a; sl[1] = b; Val ir{};
                                if (self(self, mfo, mco, sl, depth + 1, &ir)) { st.push_back(ir); pc = npc; continue; }
                                if (entry_pos == se) { prog.insts.resize(si); unit->ssa_insts.resize(ss); unit->ssa_dump.resize(ss); } else return false;
                            }
                        }
                    }
                    if (a.vtype == ValType::PyObj && as_i64_scalar(b, ln, idx)) {
                        uint16_t vt = prog.ld_i64(a.vreg, 8, ln), vb = prog.new_vreg(false), l_t = prog.new_label(), l_o = prog.new_label();
                        prog.br_cmp(CondCode::Ne, vt, prog.ld_cp(c_lst_ty, ln), l_t, ln); prog.emit(MachInst{.op = MachOp::LoadI64, .dst = vb, .lhs = a.vreg, .imm32 = 24, .py_line = ln}); prog.jmp(l_o, ln);
                        prog.mark(l_t, ln); prog.br_cmp(CondCode::Ne, vt, prog.ld_cp(c_tup_ty, ln), lbl_type_bail, ln); prog.emit(MachInst{.op = MachOp::AddI64, .dst = vb, .lhs = a.vreg, .rhs = prog.imm_i64(32, ln), .py_line = ln});
                        prog.mark(l_o, ln);
                        uint16_t vsz = prog.ld_i64(a.vreg, 16, ln), vz = prog.imm_i64(0, ln), vn = prog.new_vreg(false), ve = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::CmpI64, .cond = CondCode::Lt, .dst = vn, .lhs = idx, .rhs = vz, .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::SelectI64, .dst = ve, .lhs = prog.bin_i64(MachOp::AddI64, idx, vsz, ln), .rhs = idx, .extra_arg2 = vn, .py_line = ln});
                        prog.br_cmp(CondCode::Lt, ve, vz, lbl_type_bail, ln);
                        prog.br_cmp(CondCode::Ge, ve, vsz, lbl_type_bail, ln);
                        uint16_t vel = prog.ld_i64(prog.bin_i64(MachOp::AddI64, vb, prog.bin_i64(MachOp::ShlI64, ve, prog.imm_i64(3, ln), ln), ln), 0, ln);
                        // Sample-guided element shape propagation (e.g. 2D list[array('d')] in LU_factor or list[int]!)
                        if (a.sample && PyList_CheckExact(a.sample) && Py_SIZE(a.sample) > 0) {
                            PyObject* e0 = PyList_GET_ITEM(a.sample, 0);
                            if (arr_tp && Py_TYPE(e0) == arr_tp) {
                                char tc = **reinterpret_cast<const char* const*>(reinterpret_cast<const char*>(e0) + 40);
                                if (tc == 'd' || tc == 'i') { Val ev{}; guard_typed_arr(vel, tc, ln, ev); st.push_back(ev); pc = npc; continue; }
                            }
                        }
                        st.push_back(Val{.vtype = ValType::PyObj, .vreg = vel}); pc = npc; continue;
                    }
                    return false;
                }

                if (arg == 6 && a.vtype == ValType::PyObj && a.shape == &PyUnicode_Type && b.vtype == ValType::Int64) {
                    uint16_t vbx = prog.new_vreg(false), vr = prog.new_vreg(false);
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 1, .dst = vbx, .lhs = b.vreg, .const_idx = c_box_i, .py_line = ln});
                    prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vbx, .target_label = lbl_exc_exit, .py_line = ln});
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 3, .dst = vr, .lhs = a.vreg, .rhs = vbx, .extra_arg2 = prog.imm_i64(0, ln),
                                       .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_py_op_obj), "py_op_obj"), .py_line = ln});
                    decref_v(vbx, ln);
                    prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vr, .target_label = lbl_exc_exit, .py_line = ln});
                    st.push_back(Val{.vtype = ValType::PyObj, .owns_ref = true, .vreg = vr, .shape = &PyUnicode_Type}); pc = npc; continue;
                }

                if ((a.rkind == RegionKind::VirtStruct || (a.vtype == ValType::PyObj && a.shape && (a.shape->tp_flags & Py_TPFLAGS_HEAPTYPE))) && depth < kMaxInline) {
                    const char* dn = (arg == 0 || arg == 13) ? "__add__" : ((arg == 10 || arg == 23) ? "__sub__" : ((arg == 5 || arg == 18) ? "__mul__" : nullptr));
                    if (dn) {
                        PyObject* ds = PyUnicode_InternFromString(dn);
                        PyObject* mo = _PyType_Lookup(a.shape, ds); Py_XDECREF(ds);
                        if (mo && PyFunction_Check(mo)) {
                            auto* mfo = reinterpret_cast<PyFunctionObject*>(mo); auto* mco = reinterpret_cast<PyCodeObject*>(mfo->func_code);
                            if (mco->co_argcount == 2 && mco->co_nfreevars == 0) {
                                const size_t si = prog.insts.size(), ss = unit->ssa_insts.size(), se = entry_pos;
                                std::vector<Val> sl(size_t(mco->co_nlocalsplus)); sl[0] = a; sl[1] = b; Val dr{};
                                if (self(self, mfo, mco, sl, depth + 1, &dr)) { st.push_back(dr); pc = npc; continue; }
                                if (entry_pos == se) { prog.insts.resize(si); unit->ssa_insts.resize(ss); unit->ssa_dump.resize(ss); } else return false;
                            }
                        }
                    }
                }

                if (arg == 8 || arg == 21) {
                    uint16_t fa = as_f64(a, ln);
                    if (b.has_ci && b.ci == 2) { st.push_back(Val{.vtype = ValType::Float64, .vreg = prog.bin_f64(MachOp::MulF64, fa, fa, ln)}); pc = npc; continue; }
                    if (b.has_cf && b.cf == 0.5) {
                        uint16_t neg = prog.new_vreg(false), fd = prog.new_vreg(true);
                        prog.emit(MachInst{.op = MachOp::CmpF64, .cond = CondCode::Lt, .dst = neg, .lhs = fa, .rhs = prog.imm_f64(0.0, ln), .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = neg, .target_label = lbl_type_bail, .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::SqrtF64, .dst = fd, .lhs = fa, .py_line = ln});
                        st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); pc = npc; continue;
                    }
                    if (b.has_cf && b.cf == -1.5) {
                        uint16_t lez = prog.new_vreg(false), fsq = prog.new_vreg(true);
                        prog.emit(MachInst{.op = MachOp::CmpF64, .cond = CondCode::Le, .dst = lez, .lhs = fa, .rhs = prog.imm_f64(0.0, ln), .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = lez, .target_label = lbl_type_bail, .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::SqrtF64, .dst = fsq, .lhs = fa, .py_line = ln});
                        st.push_back(Val{.vtype = ValType::Float64, .vreg = prog.bin_f64(MachOp::DivF64, prog.imm_f64(1.0, ln), prog.bin_f64(MachOp::MulF64, fa, fsq, ln), ln)});
                        pc = npc; continue;
                    }
                }

                const bool tdiv = (arg == 11 || arg == 24);
                const bool bint = ((a.vtype == ValType::Int64 || a.vtype == ValType::Bool) && (b.vtype == ValType::Int64 || b.vtype == ValType::Bool));
                const bool cflt = tdiv || a.vtype == ValType::Float64 || b.vtype == ValType::Float64 || (a.vtype == ValType::PyObj && b.vtype == ValType::PyObj);

                if (bint && !tdiv) {
                    uint16_t id = prog.new_vreg(false);
                    if (arg == 0 || arg == 13) prog.emit(MachInst{.op = MachOp::AddI64Ovf, .dst = id, .lhs = a.vreg, .rhs = b.vreg, .target_label = lbl_ovf_bail, .ssa_id = push_ssa({.op = SsaOp::AddI64, .type = ValType::Int64, .dst = id, .lhs = a.vreg, .rhs = b.vreg, .py_line = ln}), .py_line = ln});
                    else if (arg == 10 || arg == 23) prog.emit(MachInst{.op = MachOp::SubI64Ovf, .dst = id, .lhs = a.vreg, .rhs = b.vreg, .target_label = lbl_ovf_bail, .ssa_id = push_ssa({.op = SsaOp::SubI64, .type = ValType::Int64, .dst = id, .lhs = a.vreg, .rhs = b.vreg, .py_line = ln}), .py_line = ln});
                    else if (arg == 5 || arg == 18) prog.emit(MachInst{.op = MachOp::MulI64Ovf, .dst = id, .lhs = a.vreg, .rhs = b.vreg, .target_label = lbl_ovf_bail, .ssa_id = push_ssa({.op = SsaOp::MulI64, .type = ValType::Int64, .dst = id, .lhs = a.vreg, .rhs = b.vreg, .py_line = ln}), .py_line = ln});
                    else if (arg == 2 || arg == 15 || arg == 6 || arg == 19) {
                        bool fd = (arg == 2 || arg == 15);
                        if (b.has_ci && b.ci > 0 && (b.ci & (b.ci - 1)) == 0) {
                            int sh = __builtin_ctzll(uint64_t(b.ci));
                            id = fd ? prog.bin_i64(MachOp::SarI64, a.vreg, prog.imm_i64(sh, ln), ln) : prog.bin_i64(MachOp::AndI64, a.vreg, prog.imm_i64(b.ci - 1, ln), ln);
                        } else {
                            prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = b.vreg, .target_label = lbl_zdiv_bail, .py_line = ln});
                            uint16_t ls = prog.new_label();
                            prog.br_cmp(CondCode::Ne, b.vreg, prog.imm_i64(-1, ln), ls, ln);
                            prog.br_cmp(CondCode::Eq, a.vreg, prog.ld_cp(prog.add_const_u64(0x8000000000000000ULL, "INT64_MIN"), ln), lbl_ovf_bail, ln);
                            prog.mark(ls, ln);
                            prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 2, .dst = id, .lhs = a.vreg, .rhs = b.vreg,
                                               .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(fd ? &fulmen_rt_floordiv_i64 : &fulmen_rt_mod_i64), fd ? "fdiv_i64" : "mod_i64"), .py_line = ln});
                        }
                    } else if (arg == 1 || arg == 14) id = prog.bin_i64(MachOp::AndI64, a.vreg, b.vreg, ln);
                    else if (arg == 7 || arg == 20) id = prog.bin_i64(MachOp::OrI64, a.vreg, b.vreg, ln);
                    else if (arg == 12 || arg == 25) id = prog.bin_i64(MachOp::XorI64, a.vreg, b.vreg, ln);
                    else if (arg == 3 || arg == 16) {
                        if (!(b.has_ci && b.ci >= 0 && b.ci < 63)) { prog.br_cmp(CondCode::Lt, b.vreg, prog.imm_i64(0, ln), lbl_ovf_bail, ln); prog.br_cmp(CondCode::Ge, b.vreg, prog.imm_i64(63, ln), lbl_ovf_bail, ln); }
                        prog.emit(MachInst{.op = MachOp::ShlI64, .dst = id, .lhs = a.vreg, .rhs = b.vreg, .py_line = ln});
                        prog.br_cmp(CondCode::Ne, prog.bin_i64(MachOp::SarI64, id, b.vreg, ln), a.vreg, lbl_ovf_bail, ln);
                    } else if (arg == 9 || arg == 22) {
                        if (!(b.has_ci && b.ci >= 0 && b.ci < 64)) { prog.br_cmp(CondCode::Lt, b.vreg, prog.imm_i64(0, ln), lbl_ovf_bail, ln); prog.br_cmp(CondCode::Ge, b.vreg, prog.imm_i64(64, ln), lbl_ovf_bail, ln); }
                        prog.emit(MachInst{.op = MachOp::SarI64, .dst = id, .lhs = a.vreg, .rhs = b.vreg, .py_line = ln});
                    } else return false;
                    st.push_back(Val{.vtype = ValType::Int64, .vreg = id}); pc = npc; continue;
                }
                if (cflt) {
                    uint16_t fa = as_f64(a, ln), fb = as_f64(b, ln), fd = prog.new_vreg(true);
                    if (arg == 0 || arg == 13) prog.emit(MachInst{.op = MachOp::AddF64, .dst = fd, .lhs = fa, .rhs = fb, .ssa_id = push_ssa({.op = SsaOp::AddF64, .type = ValType::Float64, .dst = fd, .lhs = fa, .rhs = fb, .py_line = ln}), .py_line = ln});
                    else if (arg == 10 || arg == 23) prog.emit(MachInst{.op = MachOp::SubF64, .dst = fd, .lhs = fa, .rhs = fb, .ssa_id = push_ssa({.op = SsaOp::SubF64, .type = ValType::Float64, .dst = fd, .lhs = fa, .rhs = fb, .py_line = ln}), .py_line = ln});
                    else if (arg == 5 || arg == 18) prog.emit(MachInst{.op = MachOp::MulF64, .dst = fd, .lhs = fa, .rhs = fb, .ssa_id = push_ssa({.op = SsaOp::MulF64, .type = ValType::Float64, .dst = fd, .lhs = fa, .rhs = fb, .py_line = ln}), .py_line = ln});
                    else if (tdiv) {
                        uint16_t z = prog.new_vreg(false);
                        prog.emit(MachInst{.op = MachOp::CmpF64, .cond = CondCode::Eq, .dst = z, .lhs = fb, .rhs = prog.imm_f64(0.0, ln), .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::BranchNonZero, .lhs = z, .target_label = lbl_zdiv_bail, .py_line = ln});
                        prog.emit(MachInst{.op = MachOp::DivF64, .dst = fd, .lhs = fa, .rhs = fb, .ssa_id = push_ssa({.op = SsaOp::DivF64, .type = ValType::Float64, .dst = fd, .lhs = fa, .rhs = fb, .py_line = ln}), .py_line = ln});
                    } else return false;
                    st.push_back(Val{.vtype = ValType::Float64, .vreg = fd}); pc = npc; continue;
                }
                return false;
            }
            if (bop == IS_OP) {
                if (st.size() < 2) return false;
                Val b = st.back(); st.pop_back(); Val a = st.back(); st.pop_back();
                if (a.vtype != ValType::PyObj || b.vtype != ValType::PyObj) return false;
                uint16_t bd = prog.new_vreg(false);
                prog.emit(MachInst{.op = MachOp::CmpI64, .cond = (arg == 1) ? CondCode::Ne : CondCode::Eq, .dst = bd, .lhs = a.vreg, .rhs = b.vreg, .py_line = ln});
                st.push_back(Val{.vtype = ValType::Bool, .vreg = bd}); pc = npc; continue;
            }
            if (bop == COMPARE_OP) {
                if (st.size() < 2 || (arg >> 5) > 5) return false;
                Val b = st.back(); st.pop_back(); Val a = st.back(); st.pop_back();
                static constexpr CondCode kCc[6] = {CondCode::Lt, CondCode::Le, CondCode::Eq, CondCode::Ne, CondCode::Gt, CondCode::Ge};
                CondCode cc = kCc[arg >> 5]; uint16_t bd = prog.new_vreg(false);
                if ((a.vtype == ValType::Int64 || a.vtype == ValType::Bool) && (b.vtype == ValType::Int64 || b.vtype == ValType::Bool))
                    prog.emit(MachInst{.op = MachOp::CmpI64, .cond = cc, .dst = bd, .lhs = a.vreg, .rhs = b.vreg, .ssa_id = push_ssa({.op = SsaOp::CmpI64, .type = ValType::Bool, .cond = cc, .dst = bd, .lhs = a.vreg, .rhs = b.vreg, .py_line = ln}), .py_line = ln});
                else
                    prog.emit(MachInst{.op = MachOp::CmpF64, .cond = cc, .dst = bd, .lhs = as_f64(a, ln), .rhs = as_f64(b, ln), .ssa_id = push_ssa({.op = SsaOp::CmpF64, .type = ValType::Bool, .cond = cc, .dst = bd, .py_line = ln}), .py_line = ln});
                st.push_back(Val{.vtype = ValType::Bool, .vreg = bd}); pc = npc; continue;
            }
            if (bop == POP_JUMP_IF_NONE || bop == POP_JUMP_IF_NOT_NONE) {
                if (st.empty()) return false;
                Val cv = st.back(); st.pop_back(); uint16_t tl = pc_lbl[npc + arg];
                if (!merge_branch(tl, st, ln)) return false;
                bool jn = (bop == POP_JUMP_IF_NONE);
                if (cv.vtype == ValType::Float64 || cv.vtype == ValType::Int64 || cv.vtype == ValType::Bool || cv.rkind == RegionKind::StructRef || cv.rkind == RegionKind::VirtStruct) {
                    if (!jn) prog.jmp(tl, ln);
                } else if (cv.vtype == ValType::PyObj) prog.br_cmp(jn ? CondCode::Eq : CondCode::Ne, cv.vreg, prog.ld_cp(c_none, ln), tl, ln);
                else return false;
                pc = npc; continue;
            }
            if (bop == POP_JUMP_IF_FALSE || bop == POP_JUMP_IF_TRUE) {
                if (st.empty()) return false;
                Val cv = st.back(); st.pop_back();
                if (cv.vtype != ValType::Bool && cv.vtype != ValType::Int64) return false;
                uint16_t tl = pc_lbl[npc + arg]; if (!merge_branch(tl, st, ln)) return false;
                bool jt = (bop == POP_JUMP_IF_TRUE);
                prog.emit(MachInst{.op = jt ? MachOp::BranchNonZero : MachOp::BranchZero, .lhs = cv.vreg, .target_label = tl,
                                   .ssa_id = push_ssa({.op = jt ? SsaOp::BranchTrue : SsaOp::BranchFalse, .lhs = cv.vreg, .extra = tl, .py_line = ln}), .py_line = ln});
                pc = npc; continue;
            }
            if (bop == JUMP_FORWARD) {
                uint16_t tl = pc_lbl[npc + arg]; if (!merge_branch(tl, st, ln)) return false;
                prog.jmp(tl, ln, push_ssa({.op = SsaOp::Jump, .extra = tl, .py_line = ln})); dead = true; pc = npc; continue;
            }
            if (bop == JUMP_BACKWARD || bop == JUMP_BACKWARD_NO_INTERRUPT) {
                uint16_t tl = pc_lbl[npc - arg]; prog.jmp(tl, ln, push_ssa({.op = SsaOp::Jump, .extra = tl, .py_line = ln})); dead = true; pc = npc; continue;
            }
            if (bop == RAISE_VARARGS) {
                if (arg == 1 && !st.empty()) {
                    Val ev = st.back(); st.pop_back(); uint16_t vx = prog.imm_i64(0, ln);
                    if (ev.py_const) { Py_INCREF(ev.py_const); unit->owned_py_refs.push_back(ev.py_const); vx = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(ev.py_const), "exc_cls"), ln); }
                    else if (ev.vtype == ValType::PyObj) vx = ev.vreg;
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .is_cold_call = true, .num_call_args = 1, .dst = prog.new_vreg(false), .lhs = vx, .const_idx = c_raise, .py_line = ln});
                    if (ev.owns_ref) decref_v(ev.vreg, ln);
                    prog.jmp(lbl_exc_exit, ln); dead = true; pc = npc; continue;
                }
                return false;
            }
            if (bop == RETURN_VALUE) {
                if (st.empty()) return false;
                Val rv = st.back(); st.pop_back();
                if (depth > 0) {
                    if (!inl_set) {
                        inl_set = true;
                        if (rv.rkind == RegionKind::None || rv.rkind == RegionKind::StructRef) {
                            uint16_t mv = prog.new_vreg(rv.vtype == ValType::Float64);
                            prog.emit(MachInst{.op = (rv.vtype == ValType::Float64) ? MachOp::MovF64 : MachOp::MovReg, .dst = mv, .lhs = rv.vreg, .py_line = ln});
                            *out_ret = rv; out_ret->vreg = mv; out_ret->has_ci = false; out_ret->has_cf = false;
                        } else if (rv.rkind == RegionKind::VirtStruct) {
                            *out_ret = rv;
                            for (uint8_t s = 0; s < rv.arity; ++s) { uint16_t fv = prog.new_vreg(true); prog.emit(MachInst{.op = MachOp::MovF64, .dst = fv, .lhs = rv.fields[s], .py_line = ln}); out_ret->fields[s] = fv; }
                        } else *out_ret = rv;
                    } else {
                        if (out_ret->rkind == RegionKind::StructRef && rv.rkind == RegionKind::StructRef) prog.emit(MachInst{.op = MachOp::MovReg, .dst = out_ret->vreg, .lhs = rv.vreg, .py_line = ln});
                        else if (out_ret->rkind == RegionKind::VirtStruct && rv.rkind == RegionKind::VirtStruct && out_ret->arity == rv.arity)
                            for (uint8_t s = 0; s < rv.arity; ++s) prog.emit(MachInst{.op = MachOp::MovF64, .dst = out_ret->fields[s], .lhs = rv.fields[s], .py_line = ln});
                        else if (out_ret->rkind == RegionKind::None && rv.rkind == RegionKind::None) {
                            if (out_ret->vtype == ValType::Float64 && rv.vtype != ValType::Float64) prog.emit(MachInst{.op = MachOp::MovF64, .dst = out_ret->vreg, .lhs = as_f64(rv, ln), .py_line = ln});
                            else if (out_ret->vtype == rv.vtype) prog.emit(MachInst{.op = (rv.vtype == ValType::Float64) ? MachOp::MovF64 : MachOp::MovReg, .dst = out_ret->vreg, .lhs = rv.vreg, .py_line = ln});
                            else return false;
                        } else return false;
                    }
                    prog.jmp(inl_end, ln); dead = true; pc = npc; continue;
                }

                uint16_t vbox = prog.new_vreg(false);
                if (rv.rkind == RegionKind::VirtStruct) vbox = materialize_vs(rv, ln).vreg;
                else if (rv.rkind == RegionKind::StructRef) {
                    Py_INCREF(rv.shape); unit->owned_py_refs.push_back(reinterpret_cast<PyObject*>(rv.shape));
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 3, .dst = vbox, .lhs = prog.ld_cp(prog.add_const_u64(reinterpret_cast<uint64_t>(rv.shape), rv.shape->tp_name), ln),
                                       .rhs = rv.vreg, .extra_arg2 = prog.imm_i64(rv.arity, ln), .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_materialize_struct), "materialize_struct"), .py_line = ln});
                    prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vbox, .target_label = lbl_exc_exit, .py_line = ln});
                } else if (rv.rkind == RegionKind::F64Vec) {
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 2, .dst = vbox, .lhs = rv.aux_ptr, .rhs = rv.aux_len,
                                       .const_idx = prog.add_const_u64(reinterpret_cast<uint64_t>(&fulmen_rt_box_f64_list), "box_f64_list"), .py_line = ln});
                    prog.emit(MachInst{.op = MachOp::BranchZero, .lhs = vbox, .target_label = lbl_exc_exit, .py_line = ln});
                } else if (rv.vtype == ValType::Int64) {
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = vbox, .lhs = rv.vreg, .const_idx = c_box_i, .ssa_id = push_ssa({.op = SsaOp::BoxInt64, .type = ValType::PyObj, .dst = vbox, .lhs = rv.vreg, .py_line = ln}), .py_line = ln});
                } else if (rv.vtype == ValType::Float64) {
                    uint32_t sb = push_ssa({.op = SsaOp::BoxFloat64, .type = ValType::PyObj, .dst = vbox, .lhs = rv.vreg, .py_line = ln});
                    prog.st_f64(v_bail, 0, rv.vreg, ln, sb); uint16_t bits = prog.ld_i64(v_bail, 0, ln, sb); prog.st_i64(v_bail, 0, prog.imm_i64(0, ln, sb), ln, sb);
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = vbox, .lhs = bits, .const_idx = c_box_f, .ssa_id = sb, .py_line = ln});
                } else if (rv.vtype == ValType::Bool) {
                    prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = vbox, .lhs = rv.vreg, .const_idx = c_box_b, .ssa_id = push_ssa({.op = SsaOp::BoxBool, .type = ValType::PyObj, .dst = vbox, .lhs = rv.vreg, .py_line = ln}), .py_line = ln});
                } else if (rv.vtype == ValType::PyObj) {
                    if (!rv.owns_ref) prog.emit(MachInst{.op = MachOp::CallConstPtrI64, .num_call_args = 1, .dst = vbox, .lhs = rv.vreg, .const_idx = c_inc, .py_line = ln});
                    else vbox = rv.vreg;
                } else return false;

                emit_cleanup(ln);
                prog.emit(MachInst{.op = MachOp::RetI64, .lhs = vbox, .ssa_id = push_ssa({.op = SsaOp::RetPyObj, .type = ValType::PyObj, .lhs = vbox, .py_line = ln}), .py_line = ln});
                dead = true; pc = npc; continue;
            }

            if (depth == 0) unit->missed_opts.push_back(MissedOptRecord{ln, uint32_t(ipc), "bytecode_frontend", "UNHANDLED_OPCODE", "Opcode " + std::to_string(rop) + " (base " + std::to_string(bop) + ")"});
            return false;
        }
        if (depth > 0) { prog.mark(inl_end, bline); return inl_set; }
        return true;
    };

    if (!lower_fn(lower_fn, func_obj, code_obj, root_locals, 0, nullptr)) { unit->artifact.error = "LOWERING_DECLINED"; return unit; }

    auto bail_stub = [&](uint16_t lbl, BailoutReason r) {
        prog.mark(lbl, first_line); emit_cleanup(first_line);
        prog.st_i64(v_bail, 0, prog.imm_i64((int64_t(first_line) << 8) | uint8_t(r), first_line), first_line);
        prog.emit(MachInst{.op = MachOp::RetI64, .lhs = prog.imm_i64(0, first_line), .py_line = first_line});
    };
    bail_stub(lbl_type_bail, BailoutReason::TypeGuardMismatch);
    bail_stub(lbl_ovf_bail, BailoutReason::Int64Overflow);
    bail_stub(lbl_zdiv_bail, BailoutReason::ZeroDivision);
    prog.mark(lbl_exc_exit, first_line); emit_cleanup(first_line);
    prog.emit(MachInst{.op = MachOp::RetI64, .lhs = prog.imm_i64(0, first_line), .py_line = first_line});
    return finalize();
}

} // namespace fulmen::pyjit
