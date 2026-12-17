// SPDX-License-Identifier: MIT
#include "runtime_bridge.hpp"

#include <algorithm>
#include <bit>
#include <span>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>


namespace v16::py {
#ifdef Py_GIL_DISABLED
static_assert(sizeof(PyCriticalSection2) <= sizeof(FrameCsSlot::cs_buf));
#endif
namespace {

/// Return the span slot encoded in a stream argument.
FrameSpanSlot* span_slot(uint64_t raw) noexcept {
    return reinterpret_cast<FrameSpanSlot*>(static_cast<uintptr_t>(raw));
}


}   // namespace

/// Box a signed integer.
uint64_t py_box_i64(int64_t v) noexcept {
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
    auto* slot = static_cast<FrameCsSlot*>(slot_mem);
    if (slot->active) return;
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
int32_t
py_span_acquire_slot(void* slot_mem, uint64_t owner_obj, uint32_t, uint32_t req_flags, void*) noexcept {
    if (slot_mem == nullptr) return -1;
    auto* slot = static_cast<FrameSpanSlot*>(slot_mem);
    if (slot->active) return -1;
    int flags = PyBUF_STRIDES | PyBUF_FORMAT;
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
        result         = op == PyStreamOp::SumF64 ? substrate::tile_kernels().sum_f64(ap, n) :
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

}   // namespace v16::py
