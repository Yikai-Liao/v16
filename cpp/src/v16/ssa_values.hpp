#pragma once

// ============================================================================
// Mixed-Mode SSA Value Lattice, SROA Schema & Value Authority
// ============================================================================

#include "unboxed_recursion.hpp"

#include <cmath>
#include <limits>

namespace v16::detail {

inline constexpr int kMaxSroaFields = 16;

struct SroaClassSchema {
    bool ok = false;
    int num_fields = 0;
    std::array<PyObject*, kMaxSroaFields> names{};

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
    if (PyUnstable_Type_AssignVersionTag(tp) == 0) return s;
    if (!WatcherGraph::instance().watch_before_read_type(tp)) return s;

    if (tp->tp_flags & Py_TPFLAGS_INLINE_VALUES) {
        if (tp->tp_basicsize != abi::PYOBJECT_SIZE) return s;
        const int nk = v16::core::extract_inline_keys(tp, s.names.data(), kMaxSroaFields);
        if (nk < 1) return s;
        s.num_fields = nk;
        s.ok = true;
        return s;
    }

    int k = 0;
    if (!check_fixed_slot_class(tp, k) || k < 1 || k > kMaxSroaFields) return s;
    Py_ssize_t pos = 0;
    PyObject *key = nullptr, *val = nullptr;
    while (PyDict_Next(tp->tp_dict, &pos, &key, &val)) {
        if (Py_TYPE(val) == &PyMemberDescr_Type) {
            auto* md = reinterpret_cast<PyMemberDescrObject*>(val);
            int idx = int((md->d_member->offset - abi::PYOBJECT_SIZE) / 8);
            if (idx >= 0 && idx < k) s.names[size_t(idx)] = key;
        }
    }
    for (int i = 0; i < k; ++i) if (!s.names[size_t(i)]) return {};
    s.num_fields = k;
    s.ok = true;
    return s;
}

enum class BKind : uint8_t {
    Scalar = 0, MaybeF64, PyObj, VirtTuple, VirtStruct, VirtSlice, ListSliceView,
    MethodTarget, RangeIter, ListIter, GenIter, IterPad, NullMarker
};

enum class I64Bound : uint8_t { Unknown = 0, Fits29 = 1, Fits30 = 2, Fits31 = 3, Fits61 = 4 };

inline constexpr int64_t I64_BOUND_F29 = (1LL << 29);
inline constexpr int64_t I64_BOUND_F30 = (1LL << 30);
inline constexpr int64_t I64_BOUND_F31 = (1LL << 31) - 1;
inline constexpr int64_t I64_BOUND_F61 = (1LL << 61);

inline I64Bound classify_i64_const(int64_t c) noexcept {
    if (c >= -I64_BOUND_F29 && c <= I64_BOUND_F29) return I64Bound::Fits29;
    if (c >= -I64_BOUND_F30 && c <= I64_BOUND_F30) return I64Bound::Fits30;
    if (c >= -I64_BOUND_F31 && c <= I64_BOUND_F31) return I64Bound::Fits31;
    if (c >= -I64_BOUND_F61 && c <= I64_BOUND_F61) return I64Bound::Fits61;
    return I64Bound::Unknown;
}

inline I64Bound widen_i64_bound(I64Bound a, I64Bound b) noexcept {
    if (a == I64Bound::Unknown || b == I64Bound::Unknown) return I64Bound::Unknown;
    return (static_cast<uint8_t>(a) >= static_cast<uint8_t>(b)) ? a : b;
}

struct BVal {
    BKind kind = BKind::PyObj;
    ValType vt = ValType::PyObj;
    uint16_t vreg = kInvalidVReg;

    bool has_ci = false, has_cf = false;
    bool proven_list_f64 = false; // True iff PyList_Type param entry-validated as all exact PyFloat
    bool borrowed = false;        // True iff PyObj is backed by live root/slot/container without nursery ref
    I64Bound i64_bound = I64Bound::Unknown;
    int64_t ci = 0;
    double cf = 0.0;

    PyObject* known_const = nullptr;
    PyTypeObject* exact_tp = nullptr;
    PyObject* sample_inst = nullptr;
    PyFunctionObject* meth_fn = nullptr;
    uint32_t meth_tp_ver = 0;
    ValType elem_vt = ValType::Unknown;

    // RangeIter / ListIter / GenIter
    uint16_t aux_v1 = kInvalidVReg, aux_v2 = kInvalidVReg;
    bool pos_step = true;
    int pyslot = -1;

    // VirtTuple / VirtStruct
    uint8_t agg_n = 0;
    uint8_t slice_mask = 0;
    int sroa_id = -1;
    std::array<uint16_t, 8> agg_v{};
    std::array<ValType, 8> agg_vt{};
    std::array<PyTypeObject*, 8> agg_tp{};
    std::array<ValType, 8> agg_evt{};

    static BVal make_i64(uint16_t v, bool hc = false, int64_t c = 0, I64Bound bd = I64Bound::Unknown) {
        BVal b; b.kind = BKind::Scalar; b.vt = ValType::Int64; b.vreg = v; b.has_ci = hc; b.ci = c;
        b.i64_bound = hc ? classify_i64_const(c) : bd;
        return b;
    }
    static BVal make_f64(uint16_t v, bool hc = false, double c = 0.0) {
        BVal b; b.kind = BKind::Scalar; b.vt = ValType::Float64; b.vreg = v; b.has_cf = hc; b.cf = c; return b;
    }
    static BVal make_maybe_f64(uint16_t fv, uint16_t obj_v) {
        return {.kind = BKind::MaybeF64, .vt = ValType::Float64, .vreg = fv, .aux_v1 = obj_v};
    }
    static BVal make_bool(uint16_t v, bool hc = false, int64_t c = 0) {
        BVal b; b.kind = BKind::Scalar; b.vt = ValType::Bool; b.vreg = v; b.has_ci = hc; b.ci = c;
        b.i64_bound = I64Bound::Fits29;
        return b;
    }
    static BVal make_obj(uint16_t v, PyObject* kc = nullptr, PyTypeObject* tp = nullptr, ValType el = ValType::Unknown, PyObject* si = nullptr, bool is_borrowed = false) {
        BVal b; b.kind = BKind::PyObj; b.vt = ValType::PyObj; b.vreg = v;
        b.known_const = kc; b.exact_tp = tp ? tp : (kc ? Py_TYPE(kc) : nullptr); b.elem_vt = el; b.sample_inst = si;
        b.borrowed = is_borrowed || (kc != nullptr);
        return b;
    }
    static BVal make_null() { BVal b; b.kind = BKind::NullMarker; return b; }
    static BVal make_pad()  { BVal b; b.kind = BKind::IterPad; return b; }
};

struct VirtualObjState {
    PyTypeObject* cls = nullptr;
    SroaClassSchema schema;
    std::array<BVal, kMaxSroaFields> fields{};
    std::array<bool, kMaxSroaFields> init{};
    bool escaped = false;
};

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
inline double cpython_hypot(double x, double y) noexcept {
    double vec[2] = {std::fabs(x), std::fabs(y)};
    const bool found_nan = std::isnan(vec[0]) || std::isnan(vec[1]);
    double max_v = 0.0;
    if (vec[0] > max_v) max_v = vec[0];
    if (vec[1] > max_v) max_v = vec[1];
    if (std::isinf(max_v)) return max_v;
    if (found_nan) return std::numeric_limits<double>::quiet_NaN();
    if (max_v == 0.0) return 0.0;
    int max_e = 0;
    std::frexp(max_v, &max_e);
    double prefix = 1.0;
    if (max_e < -1023) {
        constexpr double K_DBL_MIN = std::numeric_limits<double>::min();
        vec[0] /= K_DBL_MIN;
        vec[1] /= K_DBL_MIN;
        max_v /= K_DBL_MIN;
        std::frexp(max_v, &max_e);
        prefix = K_DBL_MIN;
    }
    const double scale = std::ldexp(1.0, -max_e);
    double csum = 1.0;
    double frac1 = 0.0;
    double frac2 = 0.0;
    for (int i = 0; i < 2; ++i) {
        const double u = vec[i] * scale;
        const double p_hi = u * u;
        const double p_lo = std::fma(u, u, -p_hi);
        const double s_hi = csum + p_hi;
        const double s_lo = (csum - s_hi) + p_hi;
        csum = s_hi;
        frac1 += p_lo;
        frac2 += s_lo;
    }
    double h = std::sqrt(csum - 1.0 + (frac1 + frac2));
    const double p_hi = (-h) * h;
    const double p_lo = std::fma(-h, h, -p_hi);
    const double s_hi = csum + p_hi;
    const double s_lo = (csum - s_hi) + p_hi;
    csum = s_hi;
    frac1 += p_lo;
    frac2 += s_lo;
    const double rem = csum - 1.0 + (frac1 + frac2);
    h += rem / (2.0 * h);
    return prefix * (h / scale);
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
        case LibmId::Hypot: return reinterpret_cast<void*>(static_cast<F2>(&cpython_hypot));
        case LibmId::Atan2: return reinterpret_cast<void*>(static_cast<F2>(&std::atan2));
        default:            return nullptr;
    }
}

} // namespace v16::detail
