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

#if defined(V16_HAS_DCT8)
#include <dct8/lexical_arena.hpp>
namespace dct8::detail {
std::uint64_t lexical_enter() noexcept;
void* lexical_alloc(std::size_t bytes, std::size_t align) noexcept;
void lexical_leave(std::uint64_t mark) noexcept;
} // namespace dct8::detail
namespace v16::rt::detail {
template <typename Arena = dct8::lexical_arena>
inline uint64_t arena_enter() noexcept {
    if constexpr (requires { Arena::enter(); }) return Arena::enter();
    else return dct8::detail::lexical_enter();
}
template <typename Arena = dct8::lexical_arena>
inline void* arena_alloc(size_t bytes) noexcept {
    if constexpr (requires { Arena::alloc(bytes); }) return Arena::alloc(bytes);
    else return dct8::detail::lexical_alloc(bytes, 64u);
}
template <typename Arena = dct8::lexical_arena>
inline void arena_leave(uint64_t mark) noexcept {
    if constexpr (requires { Arena::leave(mark); }) Arena::leave(mark);
    else dct8::detail::lexical_leave(mark);
}
} // namespace v16::rt::detail
#endif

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
inline constexpr int32_t kTpVersionOff = abi::PYTYPE_VERSION_TAG_OFF;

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
inline constexpr int64_t MAX_ARENA_TENSOR_LEAVES = (1LL << 20);
inline constexpr int64_t MAX_ARENA_TENSOR_ELEMS = (1LL << 27);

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

inline PyObject* const* small_int_table() noexcept {
    return fast_small_int_table() + static_cast<size_t>(-SMALL_INT_MIN);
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

struct ArenaTensorShape {
    int rank = 0;          // 1..4 (0 = not a rectangular numeric list tensor)
    uint8_t elem_kind = 0; // 1 = Float64, 2 = Int64, 3 = Bool
};

inline ArenaTensorShape inspect_sample_list_tensor(PyObject* obj) noexcept {
    if (!obj || !PyList_CheckExact(obj)) return {};
    int rank = 0;
    PyObject* cur = obj;
    Py_ssize_t dims[4] = {};
    while (rank < 4 && cur && PyList_CheckExact(cur)) {
        Py_ssize_t n = Py_SIZE(cur);
        if (n <= 0) return {};
        dims[rank++] = n;
        PyObject* first = PyList_GET_ITEM(cur, 0);
        if (!PyList_CheckExact(first)) break;
        cur = first;
    }
    if (rank < 1 || rank > 4) return {};
    // Inspect up to 16 leaf elements across initial rows to classify homogeneous numeric element kind
    bool seen_flt = false, seen_int = false, seen_bool = false;
    auto check_leaf_list = [&](PyObject* lf) -> bool {
        if (!PyList_CheckExact(lf) || Py_SIZE(lf) != dims[rank - 1]) return false;
        Py_ssize_t lim = std::min<Py_ssize_t>(Py_SIZE(lf), 16);
        for (Py_ssize_t i = 0; i < lim; ++i) {
            PyObject* el = PyList_GET_ITEM(lf, i);
            if (PyBool_Check(el)) seen_bool = true;
            else if (PyFloat_CheckExact(el)) seen_flt = true;
            else if (PyLong_CheckExact(el)) seen_int = true;
            else return false;
        }
        return true;
    };
    if (rank == 1) {
        if (!check_leaf_list(obj)) return {};
    } else if (rank == 2) {
        Py_ssize_t rlim = std::min<Py_ssize_t>(dims[0], 8);
        for (Py_ssize_t r = 0; r < rlim; ++r)
            if (!check_leaf_list(PyList_GET_ITEM(obj, r))) return {};
    } else if (rank == 3) {
        Py_ssize_t rlim = std::min<Py_ssize_t>(dims[0], 4);
        for (Py_ssize_t r = 0; r < rlim; ++r) {
            PyObject* s1 = PyList_GET_ITEM(obj, r);
            if (!PyList_CheckExact(s1) || Py_SIZE(s1) != dims[1]) return {};
            Py_ssize_t slim = std::min<Py_ssize_t>(dims[1], 4);
            for (Py_ssize_t s = 0; s < slim; ++s)
                if (!check_leaf_list(PyList_GET_ITEM(s1, s))) return {};
        }
    } else {
        PyObject* s1 = PyList_GET_ITEM(obj, 0);
        if (!PyList_CheckExact(s1) || Py_SIZE(s1) != dims[1]) return {};
        PyObject* s2 = PyList_GET_ITEM(s1, 0);
        if (!PyList_CheckExact(s2) || Py_SIZE(s2) != dims[2]) return {};
        if (!check_leaf_list(PyList_GET_ITEM(s2, 0))) return {};
    }
    if (seen_bool && !seen_flt && !seen_int) return {rank, 3};
    if (seen_flt) return {rank, 1};
    if (seen_int) return {rank, 2};
    return {};
}

inline PyTypeObject* get_array_type() noexcept {
    static std::atomic<PyTypeObject*> s_cached{nullptr};
    PyTypeObject* cached = s_cached.load(std::memory_order_acquire);
    if (cached) return cached;
    PyObject* m = PyImport_ImportModule("array");
    if (m) {
        PyObject* c = PyObject_GetAttrString(m, "array");
        Py_DECREF(m);
        if (c && PyType_Check(c)) {
            auto* tp = reinterpret_cast<PyTypeObject*>(c);
            PyTypeObject* exp = nullptr;
            if (s_cached.compare_exchange_strong(exp, tp, std::memory_order_release, std::memory_order_acquire)) {
                return tp; // Ownership of `c` transfers to process-lifetime cache (never dangling)
            }
            Py_DECREF(c);
            return exp;
        }
        Py_XDECREF(c);
    }
    PyErr_Clear();
    return s_cached.load(std::memory_order_acquire);
}

inline const void* get_array_double_descr() noexcept {
    static std::atomic<const void*> s_cached{nullptr};
    const void* cached = s_cached.load(std::memory_order_acquire);
    if (cached) return cached;
    if (PyTypeObject* atp = get_array_type()) {
        PyObject* init_list = PyList_New(1);
        PyObject* one = init_list ? PyFloat_FromDouble(1.0) : nullptr;
        if (init_list && one) {
            PyList_SET_ITEM(init_list, 0, one);
            PyObject* args = Py_BuildValue("(sO)", "d", init_list);
            Py_DECREF(init_list);
            if (args) {
                PyObject* inst = PyObject_Call(reinterpret_cast<PyObject*>(atp), args, nullptr);
                Py_DECREF(args);
                if (inst) {
                    Py_buffer view{};
                    const void* descr = nullptr;
                    if (PyObject_GetBuffer(inst, &view, PyBUF_SIMPLE) == 0) {
                        const void* item_ptr = *reinterpret_cast<void* const*>(
                            reinterpret_cast<const char*>(inst) + abi::PYARRAY_ITEM_OFF);
                        if (item_ptr == view.buf) {
                            descr = *reinterpret_cast<const void* const*>(
                                reinterpret_cast<const char*>(inst) + abi::PYARRAY_DESCR_OFF);
                        }
                        PyBuffer_Release(&view);
                    }
                    Py_DECREF(inst);
                    if (descr) {
                        const void* exp = nullptr;
                        if (s_cached.compare_exchange_strong(exp, descr, std::memory_order_release, std::memory_order_acquire)) {
                            return descr;
                        }
                        return exp;
                    }
                }
            }
        } else {
            Py_XDECREF(init_list);
            Py_XDECREF(one);
        }
        PyErr_Clear();
    }
    return s_cached.load(std::memory_order_acquire);
}

// PEP 649 / 749 Lazy Annotation Reader (`annotationlib.Format.FORWARDREF = 3`)
// Lock-free atomic publication avoids holding any C++ lock across Python import/STW.
inline PyObject* get_annotations_forwardref(PyObject* obj) noexcept {
    static std::atomic<PyObject*> s_get_ann_fn{nullptr};
    static std::atomic<PyObject*> s_fmt_fwd{nullptr};
    static std::atomic<PyObject*> s_kwn_format{nullptr};
    PyObject* get_ann_fn = s_get_ann_fn.load(std::memory_order_acquire);
    PyObject* fmt_fwd = s_fmt_fwd.load(std::memory_order_acquire);
    PyObject* kwn_format = s_kwn_format.load(std::memory_order_acquire);
    if (!get_ann_fn || !fmt_fwd || !kwn_format) {
        if (PyObject* mod = PyImport_ImportModule("annotationlib")) {
            PyObject* fn = PyObject_GetAttrString(mod, "get_annotations");
            PyObject* fmt = PyLong_FromLong(3); // Format.FORWARDREF
            PyObject* kwn = Py_BuildValue("(s)", "format");
            Py_DECREF(mod);
            auto publish = [](std::atomic<PyObject*>& slot, PyObject* val) noexcept -> PyObject* {
                if (!val) return slot.load(std::memory_order_acquire);
                PyObject* exp = nullptr;
                if (slot.compare_exchange_strong(exp, val, std::memory_order_release, std::memory_order_acquire)) {
                    return val;
                }
                Py_DECREF(val);
                return exp;
            };
            get_ann_fn = publish(s_get_ann_fn, fn);
            fmt_fwd = publish(s_fmt_fwd, fmt);
            kwn_format = publish(s_kwn_format, kwn);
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

} // namespace v16::rt

// ============================================================================
// Orthogonal C-ABI Runtime Primitives Called by Native Unified64 Code
// ============================================================================
extern "C" {

inline uint64_t  v16_rt_ref_enter() noexcept { return v16::rt::tls_refs().enter(); }
inline PyObject* v16_rt_ref_keep(PyObject* o) noexcept { return v16::rt::tls_refs().keep(o); }
inline int64_t   v16_rt_ref_leave(uint64_t m) noexcept { v16::rt::tls_refs().leave(m); return 0; }
inline int64_t   v16_rt_rec_enter() noexcept { int64_t& d = v16::rt::tls_rec_depth(); if (d >= 900) return 0; ++d; return 1; }
inline int64_t   v16_rt_rec_leave() noexcept { --v16::rt::tls_rec_depth(); return 0; }
inline int64_t   v16_rt_raise_rec_error() noexcept {
    PyErr_SetString(PyExc_RecursionError, "maximum recursion depth exceeded");
    return 0;
}

inline int64_t v16_rt_store_pyslot(PyObject** slot, PyObject* val) noexcept {
    Py_XINCREF(val);
    PyObject* old = *slot;
    *slot = val;
    Py_XDECREF(old);
    return 0;
}
inline int64_t v16_rt_move_pyslot(PyObject** slot, PyObject* owned_val) noexcept {
    PyObject* old = *slot;
    *slot = owned_val;
    Py_XDECREF(old);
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
inline int64_t v16_rt_clear_pyslots(PyObject** slots, int64_t n) noexcept {
    for (int64_t i = 0; i < n; ++i) { Py_XDECREF(slots[i]); slots[i] = nullptr; }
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
inline PyObject* v16_rt_box_bool(int64_t b) noexcept { return Py_NewRef(b ? Py_True : Py_False); }
inline PyObject* v16_rt_incref(PyObject* o) noexcept { Py_XINCREF(o); return o; }
inline int64_t   v16_rt_decref(PyObject* o) noexcept { Py_XDECREF(o); return 0; }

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
    if (b == 0.0) { *status_out = 0; return 1.0; }
    if (a == 0.0 && b < 0.0 && std::isfinite(b)) {
        PyErr_SetString(PyExc_ZeroDivisionError, "zero to a negative power");
        *status_out = 1;
        return 0.0;
    }
    if (a < 0.0 && std::isfinite(a) && std::isfinite(b) && b != std::floor(b)) {
        *status_out = 2; // Complex result -> caller delegates to PyNumber_Power
        return 0.0;
    }
    double r = std::pow(a, b);
    if (std::isinf(r) && std::isfinite(a) && std::isfinite(b)) {
        PyErr_SetString(PyExc_OverflowError, "(34, 'Result too large')");
        *status_out = 1;
        return 0.0;
    }
    *status_out = 0;
    return r;
}
inline int64_t v16_rt_raise_overflow() noexcept {
    PyErr_SetString(PyExc_OverflowError, "(34, 'Result too large')");
    return 0;
}
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
inline void v16_rt_scale_bias_ieee_f64(
    double* dst, const double* src, double scale, double bias, int64_t n, int64_t sb_flags) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (sb_flags == 1) {
        for (int64_t i = 0; i < n; ++i) dst[i] = src[i] * scale;
    } else if (sb_flags == 2) {
        for (int64_t i = 0; i < n; ++i) dst[i] = src[i] + bias;
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const double prod = src[i] * scale;
            dst[i] = prod + bias;
        }
    }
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
inline PyObject* v16_rt_call_orig_self(PyObject* fn_obj, PyObject* const* args, int64_t nargs) noexcept {
    return v16::call_orig_vectorcall(
        reinterpret_cast<PyFunctionObject*>(fn_obj), args, static_cast<size_t>(nargs), nullptr);
}
inline int64_t v16_rt_method_unshadowed(PyObject* self, PyObject* name) noexcept {
    return v16::rt::instance_has_no_shadowing_attr(self, Py_TYPE(self), name) ? 1 : 0;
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
inline int64_t v16_rt_list_store_f64_slow(PyObject* lo, int64_t idx, uint64_t bits) noexcept {
    double d = 0.0; std::memcpy(&d, &bits, 8);
    PyObject* nf = PyFloat_FromDouble(d); if (!nf) return 0;
    auto* lst = reinterpret_cast<PyListObject*>(lo);
    PyObject* old = lst->ob_item[idx]; lst->ob_item[idx] = nf; Py_DECREF(old);
    return 1;
}
inline int64_t v16_rt_slot_store_f64_slow(PyObject* o, int64_t off, uint64_t bits) noexcept {
    double d = 0.0; std::memcpy(&d, &bits, 8);
    PyObject* nf = PyFloat_FromDouble(d); if (!nf) return 0;
    auto* sl = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(o) + off);
    PyObject* old = *sl; *sl = nf; Py_XDECREF(old);
    return 1;
}
inline int64_t v16_rt_slot_store_i64_slow(PyObject* o, int64_t off, int64_t val) noexcept {
    PyObject* ni = PyLong_FromLongLong(val); if (!ni) return 0;
    auto* sl = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(o) + off);
    PyObject* old = *sl; *sl = ni; Py_XDECREF(old);
    return 1;
}

inline PyObject* v16_rt_getattr(PyObject* o, PyObject* name) noexcept { return PyObject_GetAttr(o, name); }
inline int64_t   v16_rt_setattr(PyObject* o, PyObject* name, PyObject* v) noexcept { return PyObject_SetAttr(o, name, v) == 0 ? 1 : 0; }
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

inline PyObject* v16_rt_binop_i64_ovf(int64_t op, int64_t a, int64_t b) noexcept {
    PyObject* pa = PyLong_FromLongLong(a);
    if (!pa) return nullptr;
    PyObject* pb = PyLong_FromLongLong(b);
    if (!pb) {
        Py_DECREF(pa);
        return nullptr;
    }
    PyObject* res = v16_rt_binop(op, pa, pb);
    Py_DECREF(pa);
    Py_DECREF(pb);
    return res;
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
    if (o == Py_True) return 1;
    if (o == Py_False || o == Py_None) return 0;
    int r = PyObject_IsTrue(o);
    return (r < 0) ? -1 : int64_t(r);
}

inline PyObject* v16_rt_vectorcall(PyObject* fn, PyObject* const* args, int64_t nargs, PyObject* kwnames) noexcept {
    return PyObject_Vectorcall(fn, args, size_t(nargs), kwnames);
}
inline PyObject* v16_rt_vcmethod(PyObject* name, PyObject* const* args, int64_t total_args, PyObject* kwnames) noexcept {
    return PyObject_VectorcallMethod(name, args, size_t(total_args) | PY_VECTORCALL_ARGUMENTS_OFFSET, kwnames);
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

inline PyObject* v16_rt_new_heap_instance(PyTypeObject* tp, PyObject* const* names, PyObject* const* fields, int64_t k) noexcept {
    PyObject* obj = v16_rt_alloc_heap_obj(tp);
    if (!obj) return nullptr;
    if (v16::core::init_inline_values(obj, tp, names, fields, k)) {
        return obj;
    }
    for (int64_t i = 0; i < k; ++i) {
        if (PyObject_SetAttr(obj, names[i], fields[i]) < 0) {
            Py_DECREF(obj);
            return nullptr;
        }
    }
    return obj;
}

inline PyObject* v16_rt_pic_getattr(PyObject* obj, v16::AttrPicSite* site, PyObject** fallback_slot) noexcept {
#if !defined(Py_GIL_DISABLED)
    PyTypeObject* tp = Py_TYPE(obj);
    const uint32_t ver = tp->tp_version_tag;
    if (__builtin_expect(ver != 0u, 1)) {
        for (int i = 0; i < 4; ++i) {
            auto& e = site->entries[i];
            if (e.tp == tp) {
                if (__builtin_expect(e.tp_ver != ver, 0)) {
                    if (!v16::ic::populate_attr_pic_entry(*site, i, tp, false)) break;
                }
                const char* base = reinterpret_cast<const char*>(obj);
                if (e.kind == 1u) {
                    if (__builtin_expect(
                            *reinterpret_cast<const void* const*>(base + v16::abi::MANAGED_DICT_OFF) == nullptr &&
                            *reinterpret_cast<const uint8_t*>(base + e.valid_off) != 0u, 1)) {
                        PyObject* v = *reinterpret_cast<PyObject* const*>(base + e.byte_off);
                        if (__builtin_expect(v != nullptr, 1)) return v;
                    }
                } else if (e.kind == 2u) {
                    PyObject* v = *reinterpret_cast<PyObject* const*>(base + e.byte_off);
                    if (__builtin_expect(v != nullptr, 1)) return v;
                } else if (e.kind == 3u && e.swar_shape) {
                    bool miss = false;
                    PyObject* v = v16::swar::read_slot_for_pic(
                        obj, static_cast<const v16::swar::SwarShapeDescriptor*>(e.swar_shape),
                        e.slot_idx, fallback_slot, miss);
                    if (!miss) return v;
                }
                break;
            }
            if (e.tp == nullptr) {
                if (v16::ic::populate_attr_pic_entry(*site, i, tp, false) && e.recipe) {
                    bool hit = false;
                    PyObject* v = v16::ic::exec_getattr_recipe(*e.recipe, obj, fallback_slot, hit);
                    if (hit) return v;
                }
                break;
            }
        }
    }
#endif
    PyObject* owned = PyObject_GetAttr(obj, site->attr_name);
    if (!owned) return nullptr;
    if (fallback_slot) {
        PyObject* prev = *fallback_slot;
        *fallback_slot = owned;
        Py_XDECREF(prev);
        return owned;
    }
    return v16::rt::tls_refs().keep(owned);
}

inline int64_t v16_rt_pic_setattr(PyObject* obj, v16::AttrPicSite* site, PyObject* val) noexcept {
#if !defined(Py_GIL_DISABLED)
    PyTypeObject* tp = Py_TYPE(obj);
    const uint32_t ver = tp->tp_version_tag;
    if (__builtin_expect(ver != 0u, 1)) {
        for (int i = 0; i < 4; ++i) {
            auto& e = site->entries[i];
            if (e.tp == nullptr) {
                if (!v16::ic::populate_attr_pic_entry(*site, i, tp, true)) break;
            }
            if (e.tp == tp) {
                if (__builtin_expect(e.tp_ver != ver, 0)) {
                    if (!v16::ic::populate_attr_pic_entry(*site, i, tp, true)) break;
                }
                if (__builtin_expect(e.can_store != 0u, 1)) {
                    char* base = reinterpret_cast<char*>(obj);
                    if (e.kind == 1u) {
                        if (v16::core::store_inline_value_obj(obj, tp, e.byte_off, e.slot_idx, val)) {
                            return 1;
                        }
                    } else if (e.kind == 2u) {
                        auto* sp = reinterpret_cast<PyObject**>(base + e.byte_off);
                        PyObject* old = *sp;
                        Py_INCREF(val);
                        *sp = val;
                        Py_XDECREF(old);
                        return 1;
                    } else if (e.kind == 3u && e.swar_shape) {
                        const int rc = v16::swar::write_slot_obj(
                            obj, static_cast<const v16::swar::SwarShapeDescriptor*>(e.swar_shape),
                            e.slot_idx, val);
                        if (rc >= 0) return rc;
                    }
                }
                break;
            }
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
    const uint32_t ver = tp->tp_version_tag;
    if (__builtin_expect(ver != 0u, 1)) {
        for (int i = 0; i < 4; ++i) {
            auto& e = site->entries[i];
            if (e.tp == nullptr) {
                if (!v16::ic::populate_attr_pic_entry(*site, i, tp, true)) break;
            }
            if (e.tp == tp) {
                if (__builtin_expect(e.tp_ver != ver, 0)) {
                    if (!v16::ic::populate_attr_pic_entry(*site, i, tp, true)) break;
                }
                if (__builtin_expect(e.can_store != 0u, 1)) {
                    char* base = reinterpret_cast<char*>(obj);
                    if (e.kind == 1u) {
                        const int64_t r = v16::core::store_inline_value_f64(obj, tp, e.byte_off, e.slot_idx, d);
                        if (r >= 0) return r;
                    } else if (e.kind == 2u) {
                        auto* sp = reinterpret_cast<PyObject**>(base + e.byte_off);
                        PyObject* old = *sp;
                        if (old && PyFloat_CheckExact(old) && Py_REFCNT(old) == 1) {
                            reinterpret_cast<PyFloatObject*>(old)->ob_fval = d;
                            return 1;
                        }
                        PyObject* nf = PyFloat_FromDouble(d);
                        if (!nf) return 0;
                        *sp = nf;
                        Py_XDECREF(old);
                        return 1;
                    } else if (e.kind == 3u && e.swar_shape) {
                        const int rc = v16::swar::write_slot_f64(
                            obj, static_cast<const v16::swar::SwarShapeDescriptor*>(e.swar_shape),
                            e.slot_idx, d);
                        if (rc >= 0) return rc;
                    }
                }
                break;
            }
        }
    }
#else
    if (v16::swar::has_swar_setattro(tp)) {
        if (const auto* shape = v16::swar::lookup_shape(tp)) {
            const int32_t slot = shape->find_slot(site->attr_name);
            if (slot >= 0 && v16::swar::is_shape_unshadowed(tp, shape)) {
                const int rc = v16::swar::write_slot_f64(obj, shape, static_cast<uint16_t>(slot), d);
                if (rc >= 0) return rc;
            }
        }
    }
#endif
    PyObject* nf = PyFloat_FromDouble(d);
    if (!nf) return 0;
    int rc = PyObject_SetAttr(obj, site->attr_name, nf);
    Py_DECREF(nf);
    return rc == 0 ? 1 : 0;
}

inline int64_t v16_rt_pic_setattr_i64(PyObject* obj, v16::AttrPicSite* site, int64_t ival) noexcept {
    PyTypeObject* tp = Py_TYPE(obj);
#if !defined(Py_GIL_DISABLED)
    const uint32_t ver = tp->tp_version_tag;
    if (__builtin_expect(ver != 0u, 1)) {
        for (int i = 0; i < 4; ++i) {
            auto& e = site->entries[i];
            if (e.tp == nullptr) {
                if (!v16::ic::populate_attr_pic_entry(*site, i, tp, true)) break;
            }
            if (e.tp == tp) {
                if (__builtin_expect(e.tp_ver != ver, 0)) {
                    if (!v16::ic::populate_attr_pic_entry(*site, i, tp, true)) break;
                }
                if (e.can_store != 0u && e.kind == 3u && e.swar_shape) {
                    // Zero-boxing direct SWAR Int64 slot store!
                    const int rc = v16::swar::write_slot_i64(
                        obj, static_cast<const v16::swar::SwarShapeDescriptor*>(e.swar_shape),
                        e.slot_idx, ival);
                    if (rc >= 0) return rc;
                }
                break;
            }
        }
    }
#else
    if (v16::swar::has_swar_setattro(tp)) {
        if (const auto* shape = v16::swar::lookup_shape(tp)) {
            const int32_t slot = shape->find_slot(site->attr_name);
            if (slot >= 0 && v16::swar::is_shape_unshadowed(tp, shape)) {
                const int rc = v16::swar::write_slot_i64(obj, shape, static_cast<uint16_t>(slot), ival);
                if (rc >= 0) return rc;
            }
        }
    }
#endif
    PyObject* ni = v16::rt::fast_box_small_i64(ival);
    if (!ni) return 0;
    int64_t ok = v16_rt_pic_setattr(obj, site, ni);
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
            if (slot_tp == tp) {
                auto& e = site->entries[i];
                if (__builtin_expect(e.tp_ver != ver, 0)) {
                    e.native_entry = nullptr;
                    e.unit_ptr = nullptr;
                    auto& rtls = v16::rt::pic_retire_state();
                    rtls.retire(e.unit_hold);
                    if (!v16::ic::populate_meth_pic_entry(*site, i, tp)) break;
                }
                if (__builtin_expect(
                        e.fn != nullptr && v16_rt_meth_pic_unshadowed(e, self, tp, site->meth_name), 1)) {
                    if (__builtin_expect(kwnames == nullptr, 1)) {
                        if (__builtin_expect(e.native_entry != nullptr, 1)) {
                            if (__builtin_expect(
                                    total_args == e.expected_nargs &&
                                    e.unit_ptr && e.unit_ptr->is_valid() &&
                                    e.fn->func_code == e.unit_ptr->code_obj &&
                                    e.fn->func_globals == e.unit_ptr->compiled_globals &&
                                    e.fn->func_builtins == e.unit_ptr->compiled_builtins, 1)) {
                                PyFunctionObject* fn_cur = e.fn;
                                vectorcallfunc orig_vc =
                                    e.orig_vectorcall ? e.orig_vectorcall : e.unit_ptr->orig_vectorcall;
                                int64_t bcode = 0;
                                auto& rtls = v16::rt::pic_retire_state();
                                ++rtls.depth;
                                PyObject* res = e.native_entry(
                                    args, total_args, reinterpret_cast<void*>(fn_cur), &bcode);
                                if (--rtls.depth == 0u && __builtin_expect(!rtls.deferred.empty(), 0)) {
                                    rtls.flush();
                                }
                                if (__builtin_expect(res != nullptr, 1)) return res;
                                if (bcode == 0) return nullptr;
                                PyErr_Clear();
                                e.native_entry = nullptr;
                                e.unit_ptr = nullptr;
                                rtls.retire(e.unit_hold);
                                e.expected_nargs = -2;
                                return orig_vc ? orig_vc(reinterpret_cast<PyObject*>(fn_cur), args, size_t(total_args), kwnames)
                                               : v16::call_orig_vectorcall(fn_cur, args, size_t(total_args), kwnames);
                            } else {
                                e.native_entry = nullptr;
                                e.unit_ptr = nullptr;
                                v16::rt::pic_retire_state().retire(e.unit_hold);
                            }
                        } else if (e.expected_nargs != -2) {
                            int32_t st = 0;
                            v16::JitNativeEntryFn ne = nullptr;
                            std::shared_ptr<v16::CompiledPyUnit> uhold;
                            vectorcallfunc orig_vc = nullptr;
                            if (v16::query_direct_jit_callee(e.fn, int32_t(total_args), ne, uhold, st, &orig_vc)) {
                                PyFunctionObject* fn_cur = e.fn;
                                vectorcallfunc bail_vc = orig_vc ? orig_vc : uhold->orig_vectorcall;
                                auto& rtls = v16::rt::pic_retire_state();
                                rtls.retire(e.unit_hold);
                                e.native_entry = ne;
                                e.orig_vectorcall = bail_vc;
                                e.unit_ptr = uhold.get();
                                e.unit_hold = std::move(uhold);
                                e.expected_nargs = int32_t(total_args);
                                int64_t bcode = 0;
                                ++rtls.depth;
                                PyObject* res = ne(args, total_args, reinterpret_cast<void*>(fn_cur), &bcode);
                                if (--rtls.depth == 0u && __builtin_expect(!rtls.deferred.empty(), 0)) {
                                    rtls.flush();
                                }
                                if (__builtin_expect(res != nullptr, 1)) return res;
                                if (bcode == 0) return nullptr;
                                PyErr_Clear();
                                e.native_entry = nullptr;
                                e.unit_ptr = nullptr;
                                rtls.retire(e.unit_hold);
                                e.expected_nargs = -2;
                                return bail_vc ? bail_vc(reinterpret_cast<PyObject*>(fn_cur), args, size_t(total_args), kwnames)
                                               : v16::call_orig_vectorcall(fn_cur, args, size_t(total_args), kwnames);
                            } else if (st == -2) {
                                e.expected_nargs = -2;
                            }
                        }
                    }
                    // `args[0]` is already `self`; strip `PY_VECTORCALL_ARGUMENTS_OFFSET` when calling
                    // a directly resolved `PyFunctionObject::vectorcall` so it cannot overwrite `args[-1]`.
                    return e.fn->vectorcall(
                        reinterpret_cast<PyObject*>(e.fn), args, size_t(total_args), kwnames);
                }
                break;
            }
            if (slot_tp == nullptr) {
                if (v16::ic::populate_meth_pic_entry(*site, i, tp)) {
                    auto& e = site->entries[i];
                    if (e.fn != nullptr && v16_rt_meth_pic_unshadowed(e, self, tp, site->meth_name)) {
                        return e.fn->vectorcall(
                            reinterpret_cast<PyObject*>(e.fn), args, size_t(total_args), kwnames);
                    }
                }
                break;
            }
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

inline PyObject* v16_rt_tuple2(PyObject* a, PyObject* b) noexcept {
    PyObject* t = PyTuple_New(2);
    if (!t) return nullptr;
    PyTuple_SET_ITEM(t, 0, Py_NewRef(a));
    PyTuple_SET_ITEM(t, 1, Py_NewRef(b));
    return t;
}

inline int64_t v16_rt_isinstance(PyObject* inst, PyObject* cls) noexcept {
    if (PyType_CheckExact(cls) || PyType_Check(cls)) {
        if (Py_TYPE(inst) == reinterpret_cast<PyTypeObject*>(cls)) return 1;
    }
    int r = PyObject_IsInstance(inst, cls);
    return (r < 0) ? -1 : int64_t(r);
}

inline int64_t v16_rt_py_to_i64(PyObject* o, int64_t* ok_out) noexcept {
    if (PyLong_CheckExact(o) && !PyBool_Check(o)) {
        int ov = 0;
        long long v = PyLong_AsLongLongAndOverflow(o, &ov);
        if (!ov) { *ok_out = 1; return int64_t(v); }
    }
    *ok_out = 0;
    return 0;
}

inline uint64_t v16_rt_arena_enter() noexcept {
#if defined(V16_HAS_DCT8)
    return v16::rt::detail::arena_enter();
#else
    return 0;
#endif
}

inline void* v16_rt_arena_alloc(size_t bytes) noexcept {
#if defined(V16_HAS_DCT8)
    return v16::rt::detail::arena_alloc(bytes);
#else
    return std::malloc(bytes ? bytes : 16u);
#endif
}

inline void v16_rt_arena_leave(uint64_t mark) noexcept {
#if defined(V16_HAS_DCT8)
    v16::rt::detail::arena_leave(mark);
#else
    (void)mark;
#endif
}

inline double* v16_rt_unbox_num_list_f64(PyObject* lo, int64_t* out_len) noexcept {
    if (!PyList_CheckExact(lo)) return nullptr;
    auto* lst = reinterpret_cast<PyListObject*>(lo);
    const int64_t n = Py_SIZE(lst); *out_len = n;
    auto* buf = static_cast<double*>(v16_rt_arena_alloc(size_t(n ? n : 1) * 8u));
    if (!buf) return nullptr;
    // Fast Highway batch check & gather when all elements are exact PyFloat!
    if (n > 0 && v16::substrate::host_simd_witness().select_reduction_kernels(size_t(n)).gather_typed_f64(
                     reinterpret_cast<void* const*>(lst->ob_item),
                     offsetof(PyObject, ob_type),
                     reinterpret_cast<uintptr_t>(&PyFloat_Type),
                     offsetof(PyFloatObject, ob_fval), buf, size_t(n))) {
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

inline int64_t* v16_rt_unbox_list_i64(PyObject* lo, int64_t* out_len) noexcept {
    if (!PyList_CheckExact(lo)) return nullptr;
    auto* lst = reinterpret_cast<PyListObject*>(lo);
    const int64_t n = Py_SIZE(lst); *out_len = n;
    auto* buf = static_cast<int64_t*>(v16_rt_arena_alloc(size_t(n ? n : 1) * 8u));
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

inline PyObject* v16_rt_box_f64_list(const double* buf, int64_t n) noexcept {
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
inline int64_t v16_rt_seq_len_f64(PyObject* obj) noexcept {
    if (PyList_CheckExact(obj)) return Py_SIZE(obj);
    if (PyObject_CheckBuffer(obj)) {
        Py_buffer v{};
        if (PyObject_GetBuffer(obj, &v, PyBUF_FORMAT | PyBUF_STRIDES) == 0) {
            const bool ok = v.buf != nullptr && v.len >= 0 && v.itemsize == 8 && v.ndim == 1 &&
                            v.suboffsets == nullptr &&
                            (!v.strides || v.strides[0] == 8) &&
                            v.format && v.format[0] == 'd' && v.format[1] == '\0';
            const int64_t n = ok ? int64_t(v.len / 8) : -1;
            PyBuffer_Release(&v);
            return n;
        }
        PyErr_Clear();
    }
    return -1;
}

inline const double* v16_rt_fetch_tile_f64(PyObject* obj, int64_t offset, int64_t count, double* dst) noexcept {
    if (offset < 0 || count < 0) return nullptr;
    if (PyList_CheckExact(obj)) {
        auto* lst = reinterpret_cast<PyListObject*>(obj);
        const Py_ssize_t n = Py_SIZE(lst);
        if (offset > n || count > n - offset) return nullptr;
        PyObject** items = lst->ob_item + offset;
        if (count > 0 && v16::substrate::host_simd_witness().select_reduction_kernels(size_t(count)).gather_typed_f64(
                             reinterpret_cast<void* const*>(items),
                             offsetof(PyObject, ob_type),
                             reinterpret_cast<uintptr_t>(&PyFloat_Type),
                             offsetof(PyFloatObject, ob_fval), dst, size_t(count))) {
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
        size_t end_elems = 0;
        size_t end_bytes = 0;
        const bool ok = v.buf != nullptr && v.len >= 0 && v.itemsize == 8 && v.ndim == 1 &&
                        v.suboffsets == nullptr &&
                        (!v.strides || v.strides[0] == 8) &&
                        v.format && v.format[0] == 'd' && v.format[1] == '\0' &&
                        !__builtin_add_overflow(static_cast<size_t>(offset), static_cast<size_t>(count), &end_elems) &&
                        !__builtin_mul_overflow(end_elems, sizeof(double), &end_bytes) &&
                        end_bytes <= static_cast<size_t>(v.len);
        if (ok && count > 0) {
            std::memcpy(dst, static_cast<const double*>(v.buf) + offset, static_cast<size_t>(count) * sizeof(double));
        }
        PyBuffer_Release(&v);
        return ok ? dst : nullptr;
    }
    PyErr_Clear();
    return nullptr;
}

inline PyObject* v16_rt_alloc_list_uninit(int64_t n) noexcept { return PyList_New(n); }

inline int64_t v16_rt_scatter_tile_f64(PyObject* list_obj, int64_t offset, const double* src, int64_t count) noexcept {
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


inline double v16_rt_py_to_f64(PyObject* o, int64_t* ok_out) noexcept {
    if (PyFloat_CheckExact(o) || PyFloat_Check(o)) { *ok_out = 1; return PyFloat_AS_DOUBLE(o); }
    if (PyLong_Check(o)) {
        double v = PyLong_AsDouble(o);
        if (v == -1.0 && PyErr_Occurred()) { *ok_out = 0; return 0.0; }
        *ok_out = 1;
        return v;
    }
    double v = PyFloat_AsDouble(o);
    if (v == -1.0 && PyErr_Occurred()) { *ok_out = 0; return 0.0; }
    *ok_out = 1;
    return v;
}

inline int64_t v16_rt_list_store_i64(PyObject* lst_o, int64_t idx, int64_t val) noexcept {
    if (PyList_CheckExact(lst_o)) {
        auto* lst = reinterpret_cast<PyListObject*>(lst_o);
        const Py_ssize_t n = Py_SIZE(lst);
        int64_t adj = (idx < 0) ? (idx + n) : idx;
        if (adj >= 0 && adj < n) {
            PyObject* nv = v16::rt::fast_box_small_i64(val);
            if (!nv) return 0;
            PyObject* old = lst->ob_item[adj];
            lst->ob_item[adj] = nv;
            Py_DECREF(old);
            return 1;
        }
    }
    PyObject* ko = PyLong_FromLongLong(idx);
    PyObject* vo = PyLong_FromLongLong(val);
    int rc = (ko && vo) ? PyObject_SetItem(lst_o, ko, vo) : -1;
    Py_XDECREF(ko);
    Py_XDECREF(vo);
    return rc == 0 ? 1 : 0;
}

inline PyObject* v16_rt_list_slice_full(PyObject* cont) noexcept {
    if (PyList_CheckExact(cont)) return PyList_GetSlice(cont, 0, PY_SSIZE_T_MAX);
    PyObject* sl = PySlice_New(Py_None, Py_None, Py_None);
    if (!sl) return nullptr;
    PyObject* r = PyObject_GetItem(cont, sl);
    Py_DECREF(sl);
    return r;
}

inline PyObject* v16_rt_eval_slice_view(
    PyObject* src_o, int64_t s_start, int64_t s_stop, int64_t s_step, int64_t s_mask) noexcept {
    if (PyList_CheckExact(src_o) && s_step != 0) {
        auto* src = reinterpret_cast<PyListObject*>(src_o);
        const Py_ssize_t sn = Py_SIZE(src);
        Py_ssize_t st = Py_ssize_t(s_step);
        if (st == 1) {
            Py_ssize_t ss = (s_mask & 1) ? 0 : Py_ssize_t(s_start);
            Py_ssize_t se = (s_mask & 2) ? sn : Py_ssize_t(s_stop);
            if (ss < 0) ss += sn;
            if (se < 0) se += sn;
            return PyList_GetSlice(src_o, ss, se);
        }
        Py_ssize_t ss = (s_mask & 1) ? (st < 0 ? sn - 1 : 0) : Py_ssize_t(s_start);
        Py_ssize_t se = (s_mask & 2) ? (st < 0 ? -sn - 1 : sn) : Py_ssize_t(s_stop);
        Py_ssize_t slen = PySlice_AdjustIndices(sn, &ss, &se, st);
        PyObject* out = PyList_New(slen);
        if (!out) return nullptr;
        PyObject** oi = reinterpret_cast<PyListObject*>(out)->ob_item;
        PyObject** si = src->ob_item;
        for (Py_ssize_t i = 0, cur = ss; i < slen; ++i, cur += st)
            oi[i] = Py_NewRef(si[cur]);
        return out;
    }
    PyObject* a = (s_mask & 1) ? Py_NewRef(Py_None) : PyLong_FromLongLong(s_start);
    PyObject* b = (s_mask & 2) ? Py_NewRef(Py_None) : PyLong_FromLongLong(s_stop);
    PyObject* c = (s_mask & 4) ? Py_NewRef(Py_None) : PyLong_FromLongLong(s_step);
    PyObject* sl = (a && b && c) ? PySlice_New(a, b, c) : nullptr;
    Py_XDECREF(a); Py_XDECREF(b); Py_XDECREF(c);
    if (!sl) return nullptr;
    PyObject* r = PyObject_GetItem(src_o, sl);
    Py_DECREF(sl);
    return r;
}

inline int64_t v16_rt_list_assign_slice_view(
    PyObject* dst_o, int64_t d_start, int64_t d_stop, int64_t d_mask,
    PyObject* src_o, int64_t s_start, int64_t s_stop, int64_t s_step, int64_t s_mask) noexcept {
    if (PyList_CheckExact(dst_o) && PyList_CheckExact(src_o) && s_step != 0 && !(s_mask & 4)) {
        auto* dst = reinterpret_cast<PyListObject*>(dst_o);
        auto* src = reinterpret_cast<PyListObject*>(src_o);
        const Py_ssize_t dn = Py_SIZE(dst), sn = Py_SIZE(src);
        Py_ssize_t ds = (d_mask & 1) ? 0 : Py_ssize_t(d_start);
        Py_ssize_t de = (d_mask & 2) ? dn : Py_ssize_t(d_stop);
        if (ds < 0) ds += dn; if (ds < 0) ds = 0; if (ds > dn) ds = dn;
        if (de < 0) de += dn; if (de < 0) de = 0; if (de > dn) de = dn;
        if (de < ds) de = ds;
        const Py_ssize_t dlen = de - ds;

        Py_ssize_t st = Py_ssize_t(s_step);
        Py_ssize_t ss = (s_mask & 1) ? (st < 0 ? sn - 1 : 0) : Py_ssize_t(s_start);
        Py_ssize_t se = (s_mask & 2) ? (st < 0 ? -sn - 1 : sn) : Py_ssize_t(s_stop);
        Py_ssize_t slen = PySlice_AdjustIndices(sn, &ss, &se, st);

        if (dst == src && st == -1 && slen == dlen && ss == de - 1) {
            PyObject** items = dst->ob_item;
            for (Py_ssize_t lo = ds, hi = de - 1; lo < hi; ++lo, --hi) {
                PyObject* tmp = items[lo];
                items[lo] = items[hi];
                items[hi] = tmp;
            }
            return 1;
        }
        if (dst != src && slen == dlen) {
            PyObject** di = dst->ob_item + ds;
            PyObject** si = src->ob_item;
            for (Py_ssize_t i = 0, cur = ss; i < slen; ++i, cur += st) {
                PyObject* nv = Py_NewRef(si[cur]);
                PyObject* old = di[i];
                di[i] = nv;
                Py_DECREF(old);
            }
            return 1;
        }
    }
    PyObject* val_o = v16_rt_eval_slice_view(src_o, s_start, s_stop, s_step, s_mask);
    if (!val_o) return 0;
    PyObject* da = (d_mask & 1) ? Py_NewRef(Py_None) : PyLong_FromLongLong(d_start);
    PyObject* db = (d_mask & 2) ? Py_NewRef(Py_None) : PyLong_FromLongLong(d_stop);
    int rc = -1;
    if (da && db) {
        PyObject* sl = PySlice_New(da, db, Py_None);
        if (sl) { rc = PyObject_SetItem(dst_o, sl, val_o); Py_DECREF(sl); }
    }
    Py_XDECREF(da); Py_XDECREF(db); Py_DECREF(val_o);
    return rc == 0 ? 1 : 0;
}


struct alignas(8) ArenaTensorSlot {
    void* data;           // +0
    PyObject* root_obj;   // +8
    int64_t dims[4];      // +16, +24, +32, +40
    int64_t strides[4];   // +48, +56, +64, +72
    int64_t rank;         // +80
    int64_t elem_kind;    // +88 (1=Float64, 2=Int64, 3=Bool)
};
static_assert(sizeof(ArenaTensorSlot) == 96, "ArenaTensorSlot must be 96 bytes");

inline int64_t v16_rt_unbox_arena_tensor(
    PyObject* obj, ArenaTensorSlot* slot, int64_t spec,
    ArenaTensorSlot* prev_slots, int64_t n_prev) noexcept {
    if (!obj || !PyList_CheckExact(obj)) return 0;
    const int rank = int(spec & 0xFF);
    const int kind = int((spec >> 8) & 0xFF);
    if (rank < 1 || rank > 4 || kind < 1 || kind > 3) return 0;

    for (int64_t p = 0; p < n_prev; ++p) {
        if (prev_slots[p].root_obj == obj) {
            if (prev_slots[p].rank != rank || prev_slots[p].elem_kind != kind) return 0;
            *slot = prev_slots[p];
            return 1;
        }
    }

    int64_t dims[4] = {1, 1, 1, 1};
    PyObject* probe = obj;
    for (int d = 0; d < rank; ++d) {
        if (!probe || !PyList_CheckExact(probe)) return 0;
        Py_ssize_t sz = Py_SIZE(probe);
        if (sz < 0 || (d < rank - 1 && sz == 0)) return 0;
        dims[d] = int64_t(sz);
        if (d + 1 < rank) probe = PyList_GET_ITEM(probe, 0);
    }

    // Collect leaf PyListObject* pointers and verify rectangularity + non-aliasing
    int64_t outer_cnt = 1;
    for (int d = 0; d < rank - 1; ++d) {
        if (__builtin_mul_overflow(outer_cnt, dims[d], &outer_cnt) ||
            outer_cnt > v16::rt::MAX_ARENA_TENSOR_LEAVES) {
            return 0;
        }
    }
    const int64_t leaf_len = dims[rank - 1];
    int64_t total_elems = 0;
    if (__builtin_mul_overflow(outer_cnt, leaf_len, &total_elems) ||
        total_elems > v16::rt::MAX_ARENA_TENSOR_ELEMS) {
        return 0; // Cap arena slice at 1 GiB without overflow
    }

    PyListObject* stack_leaves[64];
    std::unique_ptr<PyListObject*[]> heap_leaves;
    PyListObject** leaves = stack_leaves;
    if (outer_cnt > 64) {
        heap_leaves.reset(new (std::nothrow) PyListObject*[static_cast<size_t>(outer_cnt)]);
        if (!heap_leaves) return 0;
        leaves = heap_leaves.get();
    }

    if (rank == 1) {
        leaves[0] = reinterpret_cast<PyListObject*>(obj);
    } else if (rank == 2) {
        PyObject** r0 = reinterpret_cast<PyListObject*>(obj)->ob_item;
        for (int64_t i = 0; i < dims[0]; ++i) {
            PyObject* row = r0[i];
            if (!PyList_CheckExact(row) || Py_SIZE(row) != leaf_len) return 0;
            leaves[i] = reinterpret_cast<PyListObject*>(row);
        }
    } else if (rank == 3) {
        int64_t idx = 0;
        PyObject** r0 = reinterpret_cast<PyListObject*>(obj)->ob_item;
        for (int64_t i = 0; i < dims[0]; ++i) {
            PyObject* p1 = r0[i];
            if (!PyList_CheckExact(p1) || Py_SIZE(p1) != dims[1]) return 0;
            PyObject** r1 = reinterpret_cast<PyListObject*>(p1)->ob_item;
            for (int64_t j = 0; j < dims[1]; ++j) {
                PyObject* row = r1[j];
                if (!PyList_CheckExact(row) || Py_SIZE(row) != leaf_len) return 0;
                leaves[idx++] = reinterpret_cast<PyListObject*>(row);
            }
        }
    } else {
        int64_t idx = 0;
        PyObject** r0 = reinterpret_cast<PyListObject*>(obj)->ob_item;
        for (int64_t i = 0; i < dims[0]; ++i) {
            PyObject* p1 = r0[i];
            if (!PyList_CheckExact(p1) || Py_SIZE(p1) != dims[1]) return 0;
            PyObject** r1 = reinterpret_cast<PyListObject*>(p1)->ob_item;
            for (int64_t j = 0; j < dims[1]; ++j) {
                PyObject* p2 = r1[j];
                if (!PyList_CheckExact(p2) || Py_SIZE(p2) != dims[2]) return 0;
                PyObject** r2 = reinterpret_cast<PyListObject*>(p2)->ob_item;
                for (int64_t k = 0; k < dims[2]; ++k) {
                    PyObject* row = r2[k];
                    if (!PyList_CheckExact(row) || Py_SIZE(row) != leaf_len) return 0;
                    leaves[idx++] = reinterpret_cast<PyListObject*>(row);
                }
            }
        }
    }

    if (outer_cnt > 1) {
        PyListObject* sorted_ptrs[64];
        std::unique_ptr<PyListObject*[]> heap_sorted;
        PyListObject** sp = sorted_ptrs;
        if (outer_cnt > 64) {
            heap_sorted.reset(new (std::nothrow) PyListObject*[static_cast<size_t>(outer_cnt)]);
            if (!heap_sorted) return 0;
            sp = heap_sorted.get();
        }
        std::memcpy(sp, leaves, static_cast<size_t>(outer_cnt) * sizeof(PyListObject*));
        std::sort(sp, sp + outer_cnt);
        for (int64_t i = 1; i < outer_cnt; ++i)
            if (sp[i] == sp[i - 1]) return 0; // Self-aliased rows (`[[0]*N]*M`) -> bail cleanly!
    }

    void* buf = v16_rt_arena_alloc(size_t(std::max<int64_t>(total_elems, 1)) * 8);
    if (!buf) return 0;

    const auto& tk = v16::substrate::host_simd_witness().select_reduction_kernels(size_t(std::max<int64_t>(total_elems, 1)));
    const uintptr_t flt_tp = reinterpret_cast<uintptr_t>(&PyFloat_Type);
    const uintptr_t int_tp = reinterpret_cast<uintptr_t>(&PyLong_Type);

    if (kind == 1) {
        auto* dst = static_cast<double*>(buf);
        for (int64_t r = 0; r < outer_cnt; ++r) {
            PyObject** items = leaves[r]->ob_item;
            double* row_dst = dst + r * leaf_len;
            if (leaf_len > 0 && tk.gather_typed_f64(
                                    reinterpret_cast<void* const*>(items),
                                    offsetof(PyObject, ob_type), flt_tp,
                                    offsetof(PyFloatObject, ob_fval), row_dst, size_t(leaf_len)))
                continue;
            for (int64_t c = 0; c < leaf_len; ++c) {
                PyObject* el = items[c];
                // Strict exact PyFloat only: never coerce int elements to float (preserves Python int vs float semantics).
                if (reinterpret_cast<uintptr_t>(Py_TYPE(el)) != flt_tp) return 0;
                row_dst[c] = PyFloat_AS_DOUBLE(el);
            }
        }
    } else if (kind == 2) {
        auto* dst = static_cast<int64_t*>(buf);
        for (int64_t r = 0; r < outer_cnt; ++r) {
            PyObject** items = leaves[r]->ob_item;
            int64_t* row_dst = dst + r * leaf_len;
            for (int64_t c = 0; c < leaf_len; ++c) {
                PyObject* el = items[c];
                if (reinterpret_cast<uintptr_t>(Py_TYPE(el)) != int_tp) return 0;
                auto* lo = reinterpret_cast<PyLongObject*>(el);
                uintptr_t tag = lo->long_value.lv_tag;
                uintptr_t ndig = tag >> 3;
                if (ndig == 0) row_dst[c] = 0;
                else if (ndig == 1) {
                    int64_t d0 = int64_t(lo->long_value.ob_digit[0]);
                    row_dst[c] = ((tag & 3) == 2) ? -d0 : d0;
                } else {
                    int ov = 0;
                    long long v = PyLong_AsLongLongAndOverflow(el, &ov);
                    if (ov) return 0;
                    row_dst[c] = int64_t(v);
                }
            }
        }
    } else {
        auto* dst = static_cast<int64_t*>(buf);
        for (int64_t r = 0; r < outer_cnt; ++r) {
            PyObject** items = leaves[r]->ob_item;
            int64_t* row_dst = dst + r * leaf_len;
            for (int64_t c = 0; c < leaf_len; ++c) {
                PyObject* el = items[c];
                if (el == Py_True) row_dst[c] = 1;
                else if (el == Py_False) row_dst[c] = 0;
                else return 0;
            }
        }
    }

    slot->data = buf;
    slot->root_obj = obj;
    for (int d = 0; d < 4; ++d) { slot->dims[d] = 0; slot->strides[d] = 0; }
    int64_t st = 1;
    for (int d = rank - 1; d >= 0; --d) {
        slot->dims[d] = dims[d];
        slot->strides[d] = st;
        st *= dims[d];
    }
    slot->rank = rank;
    slot->elem_kind = kind;
    return 1;
}

inline int64_t v16_rt_commit_arena_tensor(const ArenaTensorSlot* slot) noexcept {
    if (!slot || !slot->root_obj || !slot->data) return 1;
    const int rank = int(slot->rank);
    const int kind = int(slot->elem_kind);
    const int64_t leaf_len = slot->dims[rank - 1];

    auto commit_leaf = [&](PyListObject* lf, int64_t base_idx) -> bool {
        PyObject** items = lf->ob_item;
        if (kind == 1) {
            const double* src = static_cast<const double*>(slot->data) + base_idx;
            for (int64_t c = 0; c < leaf_len; ++c) {
                PyObject* old = items[c];
                if (PyFloat_CheckExact(old) && Py_REFCNT(old) == 1) {
                    reinterpret_cast<PyFloatObject*>(old)->ob_fval = src[c];
                } else {
                    PyObject* nf = PyFloat_FromDouble(src[c]);
                    if (!nf) return false;
                    items[c] = nf;
                    Py_DECREF(old);
                }
            }
        } else if (kind == 2) {
            const int64_t* src = static_cast<const int64_t*>(slot->data) + base_idx;
            for (int64_t c = 0; c < leaf_len; ++c) {
                PyObject* ni = v16::rt::fast_box_small_i64(src[c]);
                if (!ni) return false;
                PyObject* old = items[c];
                items[c] = ni;
                Py_DECREF(old);
            }
        } else {
            const int64_t* src = static_cast<const int64_t*>(slot->data) + base_idx;
            for (int64_t c = 0; c < leaf_len; ++c) {
                PyObject* nb = Py_NewRef(src[c] ? Py_True : Py_False);
                PyObject* old = items[c];
                items[c] = nb;
                Py_DECREF(old);
            }
        }
        return true;
    };

    if (rank == 1) {
        return commit_leaf(reinterpret_cast<PyListObject*>(slot->root_obj), 0) ? 1 : 0;
    } else if (rank == 2) {
        PyObject** r0 = reinterpret_cast<PyListObject*>(slot->root_obj)->ob_item;
        for (int64_t i = 0; i < slot->dims[0]; ++i)
            if (!commit_leaf(reinterpret_cast<PyListObject*>(r0[i]), i * leaf_len)) return 0;
    } else if (rank == 3) {
        int64_t idx = 0;
        PyObject** r0 = reinterpret_cast<PyListObject*>(slot->root_obj)->ob_item;
        for (int64_t i = 0; i < slot->dims[0]; ++i) {
            PyObject** r1 = reinterpret_cast<PyListObject*>(r0[i])->ob_item;
            for (int64_t j = 0; j < slot->dims[1]; ++j, ++idx)
                if (!commit_leaf(reinterpret_cast<PyListObject*>(r1[j]), idx * leaf_len)) return 0;
        }
    } else {
        int64_t idx = 0;
        PyObject** r0 = reinterpret_cast<PyListObject*>(slot->root_obj)->ob_item;
        for (int64_t i = 0; i < slot->dims[0]; ++i) {
            PyObject** r1 = reinterpret_cast<PyListObject*>(r0[i])->ob_item;
            for (int64_t j = 0; j < slot->dims[1]; ++j) {
                PyObject** r2 = reinterpret_cast<PyListObject*>(r1[j])->ob_item;
                for (int64_t k = 0; k < slot->dims[2]; ++k, ++idx)
                    if (!commit_leaf(reinterpret_cast<PyListObject*>(r2[k]), idx * leaf_len)) return 0;
            }
        }
    }
    return 1;
}

inline int64_t v16_rt_alloc_local_tensor_1d(ArenaTensorSlot* slot, int64_t len, int64_t init_bits, int64_t mode) noexcept {
    // mode: 1 = fill Float64 (init_bits bitcast double), 2 = fill Int64, 3 = fill Bool, 4 = range(len) Int64
    if (len < 0 || len > (1LL << 27)) return 0;
    void* buf = v16_rt_arena_alloc(size_t(std::max<int64_t>(len, 1)) * 8);
    if (!buf) return 0;
    if (mode == 1) {
        double fv; std::memcpy(&fv, &init_bits, 8);
        auto* dst = static_cast<double*>(buf);
        for (int64_t i = 0; i < len; ++i) dst[i] = fv;
        slot->elem_kind = 1;
    } else if (mode == 4) {
        auto* dst = static_cast<int64_t*>(buf);
        for (int64_t i = 0; i < len; ++i) dst[i] = i;
        slot->elem_kind = 2;
    } else {
        auto* dst = static_cast<int64_t*>(buf);
        if (init_bits == 0) std::memset(dst, 0, size_t(len) * 8);
        else for (int64_t i = 0; i < len; ++i) dst[i] = init_bits;
        slot->elem_kind = (mode == 3) ? 3 : 2;
    }
    slot->data = buf;
    slot->root_obj = nullptr;
    slot->dims[0] = len; slot->dims[1] = 0; slot->dims[2] = 0; slot->dims[3] = 0;
    slot->strides[0] = 1; slot->strides[1] = 0; slot->strides[2] = 0; slot->strides[3] = 0;
    slot->rank = 1;
    return 1;
}

inline PyObject* v16_rt_box_arena_tensor_1d(const void* data, int64_t len, int64_t kind) noexcept {
    PyObject* out = PyList_New(Py_ssize_t(len));
    if (!out) return nullptr;
    PyObject** items = reinterpret_cast<PyListObject*>(out)->ob_item;
    if (kind == 1) {
        const auto* src = static_cast<const double*>(data);
        for (int64_t i = 0; i < len; ++i) {
            PyObject* f = PyFloat_FromDouble(src[i]);
            if (!f) { Py_DECREF(out); return nullptr; }
            items[i] = f;
        }
    } else if (kind == 2) {
        const auto* src = static_cast<const int64_t*>(data);
        for (int64_t i = 0; i < len; ++i) {
            PyObject* v = v16::rt::fast_box_small_i64(src[i]);
            if (!v) { Py_DECREF(out); return nullptr; }
            items[i] = v;
        }
    } else {
        const auto* src = static_cast<const int64_t*>(data);
        for (int64_t i = 0; i < len; ++i) items[i] = Py_NewRef(src[i] ? Py_True : Py_False);
    }
    return out;
}

inline int64_t v16_rt_slot_store_i64_fast(PyObject* obj, int64_t byte_off, int64_t val) noexcept {
    PyObject* nv = v16::rt::fast_box_small_i64(val);
    if (!nv) return 0;
    auto* slot_p = reinterpret_cast<PyObject**>(reinterpret_cast<char*>(obj) + byte_off);
    PyObject* old = *slot_p;
    *slot_p = nv;
    Py_XDECREF(old);
    return 1;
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

