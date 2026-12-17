// SPDX-License-Identifier: MIT
#include "runtime_bridge.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <span>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <vector>


namespace v16::py {
#ifdef Py_GIL_DISABLED
static_assert(sizeof(PyCriticalSection2) <= sizeof(FrameCsSlot::cs_buf));
#endif
namespace {

PyObject* small_ints[262]{};

/// Return the span slot encoded in a stream argument.
FrameSpanSlot* span_slot(uint64_t raw) noexcept {
    return reinterpret_cast<FrameSpanSlot*>(static_cast<uintptr_t>(raw));
}


}   // namespace

/// Initialize the cache of immortal small integers.
void init_small_int_cache() noexcept {
    if (small_ints[0] != nullptr) return;
    for (int value = -5; value <= 256; ++value) {
        small_ints[value + 5] = PyLong_FromLong(value);
        if (small_ints[value + 5] == nullptr) {
            for (int i = 0; i < value + 5; ++i) {
                Py_DECREF(small_ints[i]);
                small_ints[i] = nullptr;
            }
            return;
        }
    }
}

/// Box a signed integer.
uint64_t py_box_i64(int64_t v) noexcept {
    if (v >= -5 && v <= 256 && small_ints[0] != nullptr)
        return reinterpret_cast<uint64_t>(Py_NewRef(small_ints[static_cast<size_t>(v + 5)]));
    return reinterpret_cast<uint64_t>(PyLong_FromLongLong(v));
}

/// Box a double.
uint64_t py_box_f64(double v) noexcept { return reinterpret_cast<uint64_t>(PyFloat_FromDouble(v)); }

/// Unbox an exact non-boolean integer.
int64_t py_unbox_i64(uint64_t raw_obj, int32_t* err_out) noexcept {
    auto* obj      = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(raw_obj));
    int   overflow = 0;
    if (obj == nullptr || PyBool_Check(obj) || !PyLong_CheckExact(obj)) {
        if (err_out) *err_out = 1;
        return 0;
    }
    const long long value = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (overflow || PyErr_Occurred()) {
        PyErr_Clear();
        if (err_out) *err_out = 1;
        return 0;
    }
    if (err_out) *err_out = 0;
    return static_cast<int64_t>(value);
}

/// Unbox an exact float.
double py_unbox_f64(uint64_t raw_obj, int32_t* err_out) noexcept {
    auto* obj = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(raw_obj));
    if (obj == nullptr || !PyFloat_CheckExact(obj)) {
        if (err_out) *err_out = 1;
        return 0.0;
    }
    if (err_out) *err_out = 0;
    return PyFloat_AS_DOUBLE(obj);
}

/// Enter a frame-resident critical section.
void py_cs_enter_slot(void* slot_mem, uint64_t lhs_obj, uint64_t rhs_obj, uint32_t) noexcept {
#ifdef Py_GIL_DISABLED
    if (slot_mem == nullptr) return;
    auto* slot   = static_cast<FrameCsSlot*>(slot_mem);
    slot->active = 0;
    slot->kind   = 0;
    if (rhs_obj == 0) {
        auto* cs   = new (slot->cs_buf) PyCriticalSection{};
        slot->kind = 1;
        PyCriticalSection_Begin(cs, reinterpret_cast<PyObject*>(static_cast<uintptr_t>(lhs_obj)));
    } else {
        auto* cs   = new (slot->cs_buf) PyCriticalSection2{};
        slot->kind = 2;
        PyCriticalSection2_Begin(
            cs,
            reinterpret_cast<PyObject*>(static_cast<uintptr_t>(lhs_obj)),
            reinterpret_cast<PyObject*>(static_cast<uintptr_t>(rhs_obj))
        );
    }
    slot->active = 1;
#else
    (void)slot_mem;
    (void)lhs_obj;
    (void)rhs_obj;
#endif
}

/// Exit a frame-resident critical section.
void py_cs_exit_slot(void* slot_mem) noexcept {
#ifdef Py_GIL_DISABLED
    if (slot_mem == nullptr) return;
    auto* slot = static_cast<FrameCsSlot*>(slot_mem);
    if (!slot->active) return;
    if (slot->kind == 1) PyCriticalSection_End(reinterpret_cast<PyCriticalSection*>(slot->cs_buf));
    if (slot->kind == 2)
        PyCriticalSection2_End(reinterpret_cast<PyCriticalSection2*>(slot->cs_buf));
    slot->active = 0;
    slot->kind   = 0;
#else
    (void)slot_mem;
#endif
}

/// Acquire and validate a one-dimensional numeric buffer.
int32_t py_span_acquire_slot(
    void* slot_mem, uint64_t owner_obj, uint32_t, uint32_t req_flags, void*
) noexcept {
    if (slot_mem == nullptr) return -1;
    auto* slot   = static_cast<FrameSpanSlot*>(slot_mem);
    slot->active = 0;
    int flags    = PyBUF_STRIDES | PyBUF_FORMAT;
    if ((req_flags & V16_STREAM_READONLY) == 0) flags |= PyBUF_WRITABLE;
    if (PyObject_GetBuffer(
            reinterpret_cast<PyObject*>(static_cast<uintptr_t>(owner_obj)), &slot->pybuf, flags
        )
        < 0) {
        PyErr_Clear();
        return -1;
    }
    const char* fmt       = slot->pybuf.format;
    size_t      elem_size = 0;
    if (fmt != nullptr && (fmt[0] == 'd' || fmt[0] == 'f' || fmt[0] == 'q' || fmt[0] == 'l')
        && fmt[1] == '\0') {
        elem_size = fmt[0] == 'd' ? 8u : fmt[0] == 'f' ? 4u : sizeof(long);
        if (fmt[0] == 'q') elem_size = 8u;
    }
    if (slot->pybuf.ndim != 1 || elem_size == 0 || slot->pybuf.itemsize != (Py_ssize_t)elem_size
        || slot->pybuf.len < 0 || slot->pybuf.strides == nullptr) {
        PyBuffer_Release(&slot->pybuf);
        PyErr_Clear();
        return -1;
    }
    slot->view         = {};
    slot->view.ro_base = static_cast<const uint8_t*>(slot->pybuf.buf);
    if ((req_flags & V16_STREAM_READONLY) == 0)
        slot->view.rw_base = static_cast<uint8_t*>(slot->pybuf.buf);
    slot->view.stride     = slot->pybuf.strides[0];
    slot->view.elem_count = slot->pybuf.shape == nullptr ? slot->pybuf.len / slot->pybuf.itemsize :
                                                           slot->pybuf.shape[0];
    slot->view.elem_size  = static_cast<uint32_t>(elem_size);
    slot->view.stream_flags = req_flags;
    slot->active            = 1;
    return 0;
}

/// Release an acquired buffer.
void py_span_release_slot(void* slot_mem, void*) noexcept {
    if (slot_mem == nullptr) return;
    auto* slot = static_cast<FrameSpanSlot*>(slot_mem);
    if (slot->active) {
        PyBuffer_Release(&slot->pybuf);
        slot->active = 0;
    }
}

/// Execute a stream kernel using Highway for contiguous views and strict non-FMA scalar arithmetic
/// otherwise.
int64_t py_stream_exec(
    uint32_t kernel_id, const uint64_t* args, uint32_t argc, uint64_t out_raw
) noexcept {
    const auto op = static_cast<PyStreamOp>(kernel_id);
    if (args == nullptr) return 0;
    if (op == PyStreamOp::ScaleBiasF64) {
        if (argc != 3) return 0;
        auto* src = span_slot(args[0]);
        auto* dst = span_slot(out_raw);
        if (!src || !dst || !src->active || !dst->active || !dst->view.rw_base
            || src->view.elem_size != sizeof(double) || dst->view.elem_size != sizeof(double)
            || src->view.elem_count != dst->view.elem_count)
            return 0;
        const double scale = std::bit_cast<double>(args[1]);
        const double bias  = std::bit_cast<double>(args[2]);
        const size_t n     = static_cast<size_t>(src->view.elem_count);
        if (src->view.stride == 8 && dst->view.stride == 8) {
            substrate::tile_kernels().scale_bias_f64(
                reinterpret_cast<double*>(dst->view.rw_base),
                reinterpret_cast<const double*>(src->view.ro_base),
                scale,
                bias,
                n
            );
        } else {
            for (size_t i = 0; i < n; ++i) {
                double x;
                std::memcpy(&x, src->view.ro_base + i * src->view.stride, sizeof(x));
                volatile double product = x * scale;
                volatile double result  = product + bias;
                std::memcpy(
                    dst->view.rw_base + i * dst->view.stride,
                    const_cast<const double*>(&result),
                    sizeof(result)
                );
            }
        }
        return static_cast<int64_t>(n);
    }
    if ((op != PyStreamOp::SumF64 && op != PyStreamOp::DotF64)
        || argc != (op == PyStreamOp::SumF64 ? 1u : 2u))
        return 0;
    FrameSpanSlot* slots[2]
        = {span_slot(args[0]), op == PyStreamOp::DotF64 ? span_slot(args[1]) : nullptr};
    if (!slots[0] || !slots[0]->active
        || (op == PyStreamOp::DotF64 && (!slots[1] || !slots[1]->active)))
        return 0;
    auto         a      = slots[0]->view;
    auto         b      = slots[1] ? slots[1]->view : v16_stream_view{};
    double       result = 0.0;
    const size_t n      = static_cast<size_t>(a.elem_count);
    if (a.elem_size != 8 || (slots[1] && (b.elem_size != 8 || b.elem_count != a.elem_count)))
        return 0;
    if (a.stride == 8 && (!slots[1] || b.stride == 8)) {
        const auto* ap = reinterpret_cast<const double*>(a.ro_base);
        result = op == PyStreamOp::SumF64 ? substrate::tile_kernels().sum_f64(ap, n) :
                                            substrate::tile_kernels().dot_f64(
                                                ap, reinterpret_cast<const double*>(b.ro_base), n
                                            );
    } else {
        for (size_t i = 0; i < n; ++i) {
            double x;
            std::memcpy(&x, a.ro_base + i * a.stride, 8);
            if (op == PyStreamOp::SumF64)
                result = result + x;
            else {
                double y;
                std::memcpy(&y, b.ro_base + i * b.stride, 8);
                volatile double product = x * y;
                result                  = result + product;
            }
        }
    }
    return std::bit_cast<int64_t>(result);
}

namespace {

struct DeoptRuntimeState {
    std::vector<PyObject*> owned;

    bool keep(PyObject* obj, const prim::val_slot* live_vals, size_t ncount) noexcept {
        if (obj == nullptr) return false;
        if (std::find(owned.begin(), owned.end(), obj) != owned.end()) {
            Py_DECREF(obj);
            return true;
        }
        if (owned.size() >= 128 && live_vals != nullptr) {
            auto out = owned.begin();
            for (auto* current : owned) {
                const uint64_t address = reinterpret_cast<uint64_t>(current);
                bool           live    = false;
                for (size_t i = 0; i < ncount; ++i) {
                    if (live_vals[i].u64 == address) {
                        live = true;
                        break;
                    }
                }
                if (live)
                    *out++ = current;
                else
                    Py_DECREF(current);
            }
            owned.erase(out, owned.end());
        }
        try {
            owned.push_back(obj);
            return true;
        } catch (...) {
            Py_DECREF(obj);
            PyErr_NoMemory();
            return false;
        }
    }

    void release() noexcept {
        for (auto* obj : owned) Py_DECREF(obj);
        owned.clear();
    }
};
struct DeoptInvocation {
    const PyDeoptContext* ctx;
    DeoptRuntimeState     state;
};

void set_deopt_error(const char* message) noexcept {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, message);
}

PyObject* boxed_slot(prim::val_slot slot, prim::val_rep rep) noexcept {
    switch (rep) {
    case prim::val_rep::i64:
        return reinterpret_cast<PyObject*>(static_cast<uintptr_t>(py_box_i64(slot.i64)));
    case prim::val_rep::f64:
        return reinterpret_cast<PyObject*>(static_cast<uintptr_t>(py_box_f64(slot.f64)));
    case prim::val_rep::bool_: return Py_NewRef(slot.u64 != 0u ? Py_True : Py_False);
    case prim::val_rep::obj_ref:
        return reinterpret_cast<PyObject*>(static_cast<uintptr_t>(slot.obj_ref));
    default: return nullptr;
    }
}

bool assign_host_result(
    prim::val_slot&       out,
    prim::val_rep         rep,
    PyObject*             result,
    DeoptRuntimeState&    state,
    const prim::val_slot* live_vals,
    size_t                ncount
) noexcept {
    if (result == nullptr) return false;
    if (rep == prim::val_rep::obj_ref) {
        out.obj_ref = reinterpret_cast<uint64_t>(result);
        return state.keep(result, live_vals, ncount);
    }
    int32_t error = 0;
    if (rep == prim::val_rep::i64) {
        out.i64 = py_unbox_i64(reinterpret_cast<uint64_t>(result), &error);
    } else if (rep == prim::val_rep::f64) {
        out.f64 = py_unbox_f64(reinterpret_cast<uint64_t>(result), &error);
    } else if (rep == prim::val_rep::bool_) {
        if (result == Py_True || result == Py_False)
            out.u64 = result == Py_True;
        else
            error = 1;
    } else {
        error = 1;
    }
    Py_DECREF(result);
    if (error != 0) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_TypeError, "boxed continuation result has wrong type");
        return false;
    }
    return true;
}

int py_on_host_prim(
    void*                     raw_ctx,
    uint32_t                  node_id,
    const prim::prim_node&    node,
    std::span<const uint32_t> extra_args,
    prim::val_slot*           values,
    prim::step_cursor*
) noexcept {
    auto* invocation = static_cast<DeoptInvocation*>(raw_ctx);
    auto* state      = &invocation->state;
    if (state == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "missing deoptimization temporary state");
        return -1;
    }
    const auto op = static_cast<prim::prim_op>(node.op);
    if (op == prim::prim_op::safepoint_poll) { return PyErr_CheckSignals() == 0 ? 0 : -1; }
    auto rep_of = [&](uint32_t id, uint8_t flag) {
        return (node.policy & flag) != 0u ? prim::val_rep::obj_ref :
                                            invocation->ctx->frozen_resume_g->nodes[id].rep;
    };
    if (op == prim::prim_op::box) {
        PyObject* result = boxed_slot(values[node.lhs], static_cast<prim::val_rep>(node.policy));
        if (result == nullptr) {
            PyErr_SetString(PyExc_TypeError, "unsupported boxed continuation input");
            return -1;
        }
        values[node_id].obj_ref = reinterpret_cast<uint64_t>(result);
        return state->keep(result, values, invocation->ctx->frozen_resume_g->nodes.size()) ? 0 : -1;
    }
    if (op == prim::prim_op::unbox) {
        PyObject* obj
            = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(values[node.lhs].obj_ref));
        int32_t error = 0;
        if (node.rep == prim::val_rep::i64)
            values[node_id].i64 = py_unbox_i64(reinterpret_cast<uint64_t>(obj), &error);
        else if (node.rep == prim::val_rep::f64)
            values[node_id].f64 = py_unbox_f64(reinterpret_cast<uint64_t>(obj), &error);
        else
            error = 1;
        if (error != 0) {
            if (!PyErr_Occurred())
                PyErr_SetString(PyExc_TypeError, "cannot unbox continuation value");
            return -1;
        }
        return 0;
    }
    if (op == prim::prim_op::call_direct) {
        if (node.rep != prim::val_rep::obj_ref || extra_args.empty() || extra_args.size() > 2) {
            PyErr_SetString(PyExc_RuntimeError, "invalid boxed host call");
            return -1;
        }
        auto* lhs
            = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(values[extra_args[0]].obj_ref));
        PyObject* rhs    = extra_args.size() == 2 ?
                               reinterpret_cast<PyObject*>(
                                   static_cast<uintptr_t>(values[extra_args[1]].obj_ref)
                               ) :
                               nullptr;
        PyObject* result = nullptr;
        switch (static_cast<PyHostCallOp>(node.aux_id)) {
        case PyHostCallOp::Add:
            if (rhs) result = PyNumber_Add(lhs, rhs);
            break;
        case PyHostCallOp::Sub:
            if (rhs) result = PyNumber_Subtract(lhs, rhs);
            break;
        case PyHostCallOp::Mul:
            if (rhs) result = PyNumber_Multiply(lhs, rhs);
            break;
        case PyHostCallOp::Neg: result = PyNumber_Negative(lhs); break;
        case PyHostCallOp::FloorDiv:
            if (rhs) result = PyNumber_FloorDivide(lhs, rhs);
            break;
        case PyHostCallOp::Mod:
            if (rhs) result = PyNumber_Remainder(lhs, rhs);
            break;
        }
        return result
                       && assign_host_result(
                           values[node_id],
                           node.rep,
                           result,
                           *state,
                           values,
                           invocation->ctx->frozen_resume_g->nodes.size()
                       ) ?
                   0 :
                   -1;
    }
    const bool single_arg = op == prim::prim_op::unary || op == prim::prim_op::cast;
    if ((op != prim::prim_op::unary && op != prim::prim_op::cast && op != prim::prim_op::binary
         && op != prim::prim_op::divmod_floor && op != prim::prim_op::compare)
        || node.lhs == UINT32_MAX || (!single_arg && node.rhs == UINT32_MAX)) {
        PyErr_SetString(PyExc_RuntimeError, "unsupported boxed continuation primitive");
        return -1;
    }
    const prim::val_rep input_rep = op == prim::prim_op::cast ?
                                        ((node.policy & prim::HOST_PRIM_LHS_PROMOTED) != 0u ?
                                             prim::val_rep::obj_ref :
                                             static_cast<prim::val_rep>(node.policy & 0x3Fu)) :
                                        rep_of(node.lhs, prim::HOST_PRIM_LHS_PROMOTED);
    const prim::val_rep rhs_rep
        = single_arg ? input_rep : rep_of(node.rhs, prim::HOST_PRIM_RHS_PROMOTED);
    PyObject* lhs = boxed_slot(values[node.lhs], input_rep);
    PyObject* rhs = single_arg ? nullptr : boxed_slot(values[node.rhs], rhs_rep);
    if (lhs == nullptr || (!single_arg && rhs == nullptr)) {
        PyErr_SetString(PyExc_TypeError, "unsupported boxed arithmetic operand");
        if (lhs != nullptr && input_rep != prim::val_rep::obj_ref) Py_DECREF(lhs);
        if (rhs != nullptr && rhs_rep != prim::val_rep::obj_ref) Py_DECREF(rhs);
        return -1;
    }
    PyObject* result = nullptr;
    if (op == prim::prim_op::compare) {
        int rich_op = -1;
        switch (static_cast<prim::cmp_pred>(node.subop)) {
        case prim::cmp_pred::lt: rich_op = Py_LT; break;
        case prim::cmp_pred::le: rich_op = Py_LE; break;
        case prim::cmp_pred::eq: rich_op = Py_EQ; break;
        case prim::cmp_pred::ne: rich_op = Py_NE; break;
        case prim::cmp_pred::gt: rich_op = Py_GT; break;
        case prim::cmp_pred::ge: rich_op = Py_GE; break;
        default:
            if (input_rep != prim::val_rep::obj_ref) Py_DECREF(lhs);
            if (rhs_rep != prim::val_rep::obj_ref) Py_DECREF(rhs);
            PyErr_SetString(PyExc_RuntimeError, "unsupported boxed comparison predicate");
            return -1;
        }
        const int cmp = PyObject_RichCompareBool(lhs, rhs, rich_op);
        if (input_rep != prim::val_rep::obj_ref) Py_DECREF(lhs);
        if (rhs_rep != prim::val_rep::obj_ref) Py_DECREF(rhs);
        if (cmp < 0) return -1;
        values[node_id].u64 = static_cast<uint64_t>(cmp);
        return 0;
    } else if (op == prim::prim_op::cast) {
        switch (static_cast<prim::cast_kind>(node.subop)) {
        case prim::cast_kind::int_to_float_ieee: result = PyNumber_Float(lhs); break;
        case prim::cast_kind::widen_exact: result = PyNumber_Index(lhs); break;
        default: break;
        }
    } else if (op == prim::prim_op::unary) {
        switch (static_cast<prim::unary_kind>(node.subop)) {
        case prim::unary_kind::neg: result = PyNumber_Negative(lhs); break;
        case prim::unary_kind::abs: result = PyNumber_Absolute(lhs); break;
        case prim::unary_kind::bit_not: result = PyNumber_Invert(lhs); break;
        default: break;
        }
    } else if (op == prim::prim_op::binary) {
        switch (static_cast<prim::binary_kind>(node.subop)) {
        case prim::binary_kind::add: result = PyNumber_Add(lhs, rhs); break;
        case prim::binary_kind::sub: result = PyNumber_Subtract(lhs, rhs); break;
        case prim::binary_kind::mul: result = PyNumber_Multiply(lhs, rhs); break;
        case prim::binary_kind::div_ieee: result = PyNumber_TrueDivide(lhs, rhs); break;
        case prim::binary_kind::bit_and: result = PyNumber_And(lhs, rhs); break;
        case prim::binary_kind::bit_or: result = PyNumber_Or(lhs, rhs); break;
        case prim::binary_kind::bit_xor: result = PyNumber_Xor(lhs, rhs); break;
        case prim::binary_kind::shl: result = PyNumber_Lshift(lhs, rhs); break;
        case prim::binary_kind::shr: result = PyNumber_Rshift(lhs, rhs); break;
        default: break;
        }
    } else if (op == prim::prim_op::divmod_floor) {
        if (static_cast<prim::divmod_kind>(node.subop) == prim::divmod_kind::floor_div)
            result = PyNumber_FloorDivide(lhs, rhs);
        else
            result = PyNumber_Remainder(lhs, rhs);
    }
    if (!single_arg && rhs != nullptr && rhs_rep != prim::val_rep::obj_ref) Py_DECREF(rhs);
    if (input_rep != prim::val_rep::obj_ref) Py_DECREF(lhs);
    if (result == nullptr) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_RuntimeError, "unsupported boxed continuation subop");
        return -1;
    }
    if (node.rep == prim::val_rep::i64 && PyLong_CheckExact(result)) {
        int overflow = 0;
        (void)PyLong_AsLongLongAndOverflow(result, &overflow);
        if (overflow != 0) {
            if (!state->keep(result, values, invocation->ctx->frozen_resume_g->nodes.size()))
                return -1;
            values[node_id].obj_ref = reinterpret_cast<uint64_t>(result);
            return 1;
        }
    }
    return assign_host_result(
               values[node_id],
               node.rep,
               result,
               *state,
               values,
               invocation->ctx->frozen_resume_g->nodes.size()
           ) ?
               0 :
               -1;
}

int py_on_return(
    void*,
    std::span<const prim::val_slot> values,
    std::span<const prim::val_rep>  reps,
    uint64_t*                       out_obj
) noexcept {
    if (PyErr_Occurred()) PyErr_Clear();
    if (values.empty() || reps.empty()) {
        *out_obj = 0;
        return 0;
    }
    const prim::val_slot value = values[0];
    switch (reps[0]) {
    case prim::val_rep::i64: *out_obj = py_box_i64(value.i64); break;
    case prim::val_rep::f64: *out_obj = py_box_f64(value.f64); break;
    case prim::val_rep::bool_:
        *out_obj = reinterpret_cast<uint64_t>(Py_NewRef(value.u64 != 0u ? Py_True : Py_False));
        break;
    case prim::val_rep::obj_ref:
        *out_obj = reinterpret_cast<uint64_t>(
            Py_XNewRef(reinterpret_cast<PyObject*>(static_cast<uintptr_t>(value.obj_ref)))
        );
        break;
    default:
        *out_obj = 0;
        PyErr_SetString(PyExc_TypeError, "unsupported continuation return representation");
        return -1;
    }
    if (*out_obj == 0 && !PyErr_Occurred()) PyErr_NoMemory();
    return *out_obj != 0 ? 0 : -1;
}

int py_on_lock_cs(
    void* raw_ctx, uint16_t slot, uint64_t lhs, uint64_t rhs, prim::step_cursor* cur
) noexcept {
    auto* ctx = const_cast<PyDeoptContext*>(static_cast<DeoptInvocation*>(raw_ctx)->ctx);
    void* mem = ctx->res_layout.cs_slot_ptr(cur->host_res_base, slot);
    if (mem == nullptr) return -1;
    py_cs_enter_slot(mem, lhs, rhs, slot);
    return 0;
}

int py_on_unlock_cs(void* raw_ctx, uint16_t slot, prim::step_cursor* cur) noexcept {
    auto* ctx = const_cast<PyDeoptContext*>(static_cast<DeoptInvocation*>(raw_ctx)->ctx);
    void* mem = ctx->res_layout.cs_slot_ptr(cur->host_res_base, slot);
    if (mem == nullptr) return -1;
    py_cs_exit_slot(mem);
    return 0;
}

void py_on_release_span(void* raw_ctx, uint8_t slot, prim::step_cursor* cur) noexcept {
    auto* ctx = const_cast<PyDeoptContext*>(static_cast<DeoptInvocation*>(raw_ctx)->ctx);
    py_span_release_slot(ctx->res_layout.span_slot_ptr(cur->host_res_base, slot), nullptr);
}

}   // namespace

uint32_t py_on_deopt_spill_frame(
    const substrate::deopt_spill_frame* frame, void* deopt_ctx
) noexcept {
    auto* call_out
        = frame == nullptr ? nullptr : static_cast<prim::prim_call_out*>(frame->call_out);
    auto* ctx = static_cast<PyDeoptContext*>(deopt_ctx);
    if (frame == nullptr || call_out == nullptr || deopt_ctx == nullptr
        || ctx->frozen_resume_g == nullptr
        || frame->cutpoint_id >= ctx->frozen_resume_g->cutpoints.size()
        || (frame->slot_count != 0u && frame->live_slots == nullptr)) {
        set_deopt_error("invalid live-frame deoptimization metadata");
        if (call_out != nullptr) call_out->status = V16_STATUS_EXC;
        return V16_STATUS_EXC;
    }
    prim::step_cursor cursor{};
    cursor.fault_kind     = static_cast<uint16_t>(frame->fault_kind);
    cursor.host_res_base  = frame->host_res_base;
    const uint32_t copy_n = std::min(frame->slot_count, V16_HOT_SLOTS);
    for (uint32_t i = 0; i < copy_n; ++i) {
        cursor.slots[i] = frame->live_slots[i];
        cursor.assigned_mask_lo |= 1u << i;
    }
    std::array<prim::val_slot, V16_MAX_LOCALS - V16_HOT_SLOTS> ext_locals{};
    std::array<uint8_t, V16_MAX_LOCALS - V16_HOT_SLOTS>        ext_assigned{};
    if (frame->slot_count > V16_HOT_SLOTS) {
        const uint32_t ext_n    = std::min(frame->slot_count, V16_MAX_LOCALS) - V16_HOT_SLOTS;
        cursor.ext_locals       = ext_locals.data();
        cursor.ext_assigned     = ext_assigned.data();
        cursor.ext_locals_count = ext_n;
        for (uint32_t i = 0; i < ext_n; ++i) {
            cursor.ext_locals[i]   = frame->live_slots[V16_HOT_SLOTS + i];
            cursor.ext_assigned[i] = 1u;
        }
    }
    DeoptInvocation   invocation{ctx, {}};
    prim::resume_host host{};
    host.ctx                         = &invocation;
    host.entry_is_post_call          = ctx->entry_is_post_call;
    host.on_lock_cs                  = py_on_lock_cs;
    host.on_unlock_cs                = py_on_unlock_cs;
    host.on_release_span             = py_on_release_span;
    host.on_host_prim                = py_on_host_prim;
    host.on_return                   = py_on_return;
    const prim::resume_result result = prim::resume_boxed(
        *ctx->frozen_resume_g, cursor, ctx->frozen_resume_g->cutpoints[frame->cutpoint_id], host
    );
    invocation.state.release();
    if (result.status == prim::resume_status::returned) {
        call_out->status          = V16_STATUS_BOXED;
        call_out->rets[0].obj_ref = result.obj_ref;
        return V16_STATUS_BOXED;
    }
    set_deopt_error("boxed continuation failed");
    call_out->status = V16_STATUS_EXC;
    return V16_STATUS_EXC;
}

}   // namespace v16::py
