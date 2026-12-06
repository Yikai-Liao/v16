#pragma once

// ============================================================================
// Mixed-Mode SSA Value Lattice, SROA Schema & Boxing/Unboxing Authority
// ============================================================================

#include "unboxed_recursion.hpp"

namespace fulmen::pyjit::detail {

struct SroaClassSchema {
    bool ok = false;
    int num_fields = 0;
    std::array<PyObject*, 8> names{};

    int index_of(PyObject* nm) const noexcept {
        for (int i = 0; i < num_fields; ++i)
            if (names[size_t(i)] && PyUnicode_Compare(names[size_t(i)], nm) == 0) return i;
        return -1;
    }
};

inline SroaClassSchema inspect_sroa_class(PyTypeObject* tp) noexcept {
    SroaClassSchema s;
    if (!tp || !(tp->tp_flags & Py_TPFLAGS_HEAPTYPE) || tp->tp_itemsize != 0) return s;
    if (tp->tp_new != PyBaseObject_Type.tp_new || tp->tp_finalize != nullptr) return s;

    if (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) {
        if (tp->tp_basicsize != 16) return s;
        PyDictKeysObject* dk = reinterpret_cast<PyHeapTypeObject*>(tp)->ht_cached_keys;
        if (!dk || !DK_IS_UNICODE(dk) || dk->dk_nentries < 1 || dk->dk_nentries > 8) return s;
        PyDictUnicodeEntry* e = DK_UNICODE_ENTRIES(dk);
        for (Py_ssize_t i = 0; i < dk->dk_nentries; ++i) {
            if (!e[i].me_key) return s;
            s.names[size_t(i)] = e[i].me_key;
        }
        s.num_fields = int(dk->dk_nentries);
        s.ok = true;
        return s;
    }

    int k = 0;
    if (!check_fixed_slot_class(tp, k) || k < 1 || k > 8) return s;
    Py_ssize_t pos = 0;
    PyObject *key = nullptr, *val = nullptr;
    while (PyDict_Next(tp->tp_dict, &pos, &key, &val)) {
        if (Py_TYPE(val) == &PyMemberDescr_Type) {
            auto* md = reinterpret_cast<PyMemberDescrObject*>(val);
            int idx = int((md->d_member->offset - 16) / 8);
            if (idx >= 0 && idx < k) s.names[size_t(idx)] = key;
        }
    }
    for (int i = 0; i < k; ++i) if (!s.names[size_t(i)]) return {};
    s.num_fields = k;
    s.ok = true;
    return s;
}

enum class BKind : uint8_t {
    Scalar = 0, PyObj, VirtTuple, VirtStruct, MethodTarget, RangeIter, ListIter, GenIter, IterPad, NullMarker
};

struct BVal {
    BKind kind = BKind::PyObj;
    ValType vt = ValType::PyObj;
    uint16_t vreg = kInvalidVReg;

    bool has_ci = false, has_cf = false;
    int64_t ci = 0;
    double cf = 0.0;

    PyObject* known_const = nullptr;
    PyTypeObject* exact_tp = nullptr;
    PyObject* sample_inst = nullptr;
    ValType elem_vt = ValType::Unknown;

    // RangeIter / ListIter / GenIter
    uint16_t aux_v1 = kInvalidVReg, aux_v2 = kInvalidVReg;
    bool pos_step = true;
    int pyslot = -1;

    // VirtTuple / VirtStruct (up to 8 fields)
    uint8_t agg_n = 0;
    int sroa_id = -1;
    std::array<uint16_t, 8> agg_v{};
    std::array<ValType, 8> agg_vt{};

    static BVal make_i64(uint16_t v, bool hc = false, int64_t c = 0) {
        BVal b; b.kind = BKind::Scalar; b.vt = ValType::Int64; b.vreg = v; b.has_ci = hc; b.ci = c; return b;
    }
    static BVal make_f64(uint16_t v, bool hc = false, double c = 0.0) {
        BVal b; b.kind = BKind::Scalar; b.vt = ValType::Float64; b.vreg = v; b.has_cf = hc; b.cf = c; return b;
    }
    static BVal make_bool(uint16_t v, bool hc = false, int64_t c = 0) {
        BVal b; b.kind = BKind::Scalar; b.vt = ValType::Bool; b.vreg = v; b.has_ci = hc; b.ci = c; return b;
    }
    static BVal make_obj(uint16_t v, PyObject* kc = nullptr, PyTypeObject* tp = nullptr, ValType el = ValType::Unknown, PyObject* si = nullptr) {
        BVal b; b.kind = BKind::PyObj; b.vt = ValType::PyObj; b.vreg = v;
        b.known_const = kc; b.exact_tp = tp ? tp : (kc ? Py_TYPE(kc) : nullptr); b.elem_vt = el; b.sample_inst = si;
        return b;
    }
    static BVal make_null() { BVal b; b.kind = BKind::NullMarker; return b; }
    static BVal make_pad()  { BVal b; b.kind = BKind::IterPad; return b; }
};

struct VirtualObjState {
    PyTypeObject* cls = nullptr;
    SroaClassSchema schema;
    std::array<BVal, 8> fields{};
    std::array<bool, 8> init{};
    bool escaped = false;
    uint16_t mat_vreg = kInvalidVReg;
};

inline double libm_eval1(LibmId id, double x) noexcept {
    switch (id) {
        case LibmId::Sin: return std::sin(x);   case LibmId::Cos: return std::cos(x);
        case LibmId::Sqrt: return std::sqrt(x); case LibmId::Exp: return std::exp(x);
        case LibmId::Log: return std::log(x);   case LibmId::Fabs: return std::fabs(x);
        case LibmId::Tan: return std::tan(x);   case LibmId::Floor: return std::floor(x);
        case LibmId::Ceil: return std::ceil(x); default: return x;
    }
}

inline void* libm_fn_ptr(LibmId id) noexcept {
    using F1 = double (*)(double);
    using F2 = double (*)(double, double);
    switch (id) {
        case LibmId::Sin:   return reinterpret_cast<void*>(static_cast<F1>(&std::sin));
        case LibmId::Cos:   return reinterpret_cast<void*>(static_cast<F1>(&std::cos));
        case LibmId::Sqrt:  return reinterpret_cast<void*>(static_cast<F1>(&std::sqrt));
        case LibmId::Exp:   return reinterpret_cast<void*>(static_cast<F1>(&std::exp));
        case LibmId::Log:   return reinterpret_cast<void*>(static_cast<F1>(&std::log));
        case LibmId::Fabs:  return reinterpret_cast<void*>(static_cast<F1>(&std::fabs));
        case LibmId::Tan:   return reinterpret_cast<void*>(static_cast<F1>(&std::tan));
        case LibmId::Floor: return reinterpret_cast<void*>(static_cast<F1>(&std::floor));
        case LibmId::Ceil:  return reinterpret_cast<void*>(static_cast<F1>(&std::ceil));
        case LibmId::Pow:   return reinterpret_cast<void*>(static_cast<F2>(&std::pow));
        case LibmId::Hypot: return reinterpret_cast<void*>(static_cast<F2>(&std::hypot));
        case LibmId::Atan2: return reinterpret_cast<void*>(static_cast<F2>(&std::atan2));
        default:            return nullptr;
    }
}

} // namespace fulmen::pyjit::detail
