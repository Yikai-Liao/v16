// SPDX-License-Identifier: MIT
#include "runtime_bridge.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <new>
#include <span>
#include <vector>
#include "substrate/prim/scalar_eval.hpp"

namespace v16::py {
#ifdef Py_GIL_DISABLED
static_assert(sizeof(PyCriticalSection2) <= sizeof(FrameCsSlot::cs_buf));
#endif
namespace {
PyObject*      small_ints[262]{};
FrameSpanSlot* span_slot(uint64_t x) noexcept {
    return reinterpret_cast<FrameSpanSlot*>(static_cast<uintptr_t>(x));
}
using BFn = PyObject* (*)(PyObject*, PyObject*);
using UFn = PyObject* (*)(PyObject*);
constexpr BFn binary[]
    = {PyNumber_Add,
       PyNumber_Subtract,
       PyNumber_Multiply,
       PyNumber_TrueDivide,
       PyNumber_And,
       PyNumber_Or,
       PyNumber_Xor,
       PyNumber_Lshift,
       PyNumber_Rshift};
constexpr UFn unary[] = {PyNumber_Negative, PyNumber_Invert, PyNumber_Absolute};

struct DeoptRuntimeState {
    std::vector<PyObject*> owned;
    bool                   keep(PyObject* x, const prim::val_slot* live, size_t n) noexcept {
        if (!x) return false;
        if (std::find(owned.begin(), owned.end(), x) != owned.end()) {
            Py_DECREF(x);
            return true;
        }
        if (owned.size() >= 128 && live) {
            auto out = owned.begin();
            for (auto* p : owned) {
                bool found = false;
                for (size_t i = 0; i < n; ++i)
                    if (live[i].u64 == reinterpret_cast<uint64_t>(p)) {
                        found = true;
                        break;
                    }
                if (found)
                    *out++ = p;
                else
                    Py_DECREF(p);
            }
            owned.erase(out, owned.end());
        }
        try {
            owned.push_back(x);
            return true;
        } catch (...) {
            Py_DECREF(x);
            PyErr_NoMemory();
            return false;
        }
    }
    void release() noexcept {
        for (auto* p : owned) Py_DECREF(p);
        owned.clear();
    }
};
struct DeoptInvocation {
    const PyDeoptContext* ctx;
    DeoptRuntimeState     state;
};
void set_deopt_error(const char* s) noexcept {
    if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, s);
}
int fail(const char* s) noexcept {
    PyErr_SetString(PyExc_RuntimeError, s);
    return -1;
}
int fail_type(const char* s) noexcept {
    PyErr_SetString(PyExc_TypeError, s);
    return -1;
}

PyObject* boxed(prim::val_slot x, prim::val_rep r) noexcept {
    switch (r) {
    case prim::val_rep::i64: return reinterpret_cast<PyObject*>(py_box_i64(x.i64));
    case prim::val_rep::f64: return reinterpret_cast<PyObject*>(py_box_f64(x.f64));
    case prim::val_rep::bool_: return Py_NewRef(x.u64 ? Py_True : Py_False);
    case prim::val_rep::obj_ref: return reinterpret_cast<PyObject*>(x.obj_ref);
    default: return nullptr;
    }
}
void drop(PyObject* x, prim::val_rep r) noexcept {
    if (x && r != prim::val_rep::obj_ref) Py_DECREF(x);
}
void drop_pair(PyObject* a, prim::val_rep ar, PyObject* b, prim::val_rep br) noexcept {
    drop(a, ar);
    drop(b, br);
}
bool assign(
    prim::val_slot&       out,
    prim::val_rep         r,
    PyObject*             x,
    DeoptRuntimeState&    state,
    const prim::val_slot* live,
    size_t                n
) noexcept {
    if (!x) return false;
    if (r == prim::val_rep::obj_ref) {
        out.obj_ref = reinterpret_cast<uint64_t>(x);
        return state.keep(x, live, n);
    }
    int32_t error = 0;
    if (r == prim::val_rep::i64)
        out.i64 = py_unbox_i64(reinterpret_cast<uint64_t>(x), &error);
    else if (r == prim::val_rep::f64)
        out.f64 = py_unbox_f64(reinterpret_cast<uint64_t>(x), &error);
    else if (r == prim::val_rep::bool_ && (x == Py_True || x == Py_False))
        out.u64 = x == Py_True;
    else
        error = 1;
    Py_DECREF(x);
    if (error) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_TypeError, "boxed continuation result has wrong type");
        return false;
    }
    return true;
}
PyObject* direct_call(PyHostCallOp op, PyObject* a, PyObject* b) noexcept {
    using F = PyObject* (*)(PyObject*, PyObject*);
    static constexpr F f[]
        = {PyNumber_Add,
           PyNumber_Subtract,
           PyNumber_Multiply,
           nullptr,
           PyNumber_FloorDivide,
           PyNumber_Remainder};
    if (op == PyHostCallOp::Neg) return PyNumber_Negative(a);
    const auto i = static_cast<unsigned>(op);
    return b && i < std::size(f) && f[i] ? f[i](a, b) : nullptr;
}
PyObject* primitive_call(prim::prim_op op, unsigned sub, PyObject* a, PyObject* b) noexcept {
    if (op == prim::prim_op::cast) {
        static constexpr UFn cast[] = {PyNumber_Index, PyNumber_Float, nullptr, nullptr};
        return sub < std::size(cast) && cast[sub] ? cast[sub](a) : nullptr;
    }
    if (op == prim::prim_op::unary)
        return sub < std::size(unary) && unary[sub] ? unary[sub](a) : nullptr;
    if (op == prim::prim_op::binary) return sub < std::size(binary) ? binary[sub](a, b) : nullptr;
    return static_cast<prim::divmod_kind>(sub) == prim::divmod_kind::floor_div ?
               PyNumber_FloorDivide(a, b) :
               PyNumber_Remainder(a, b);
}

int py_on_host_prim(
    void*                     raw,
    uint32_t                  id,
    const prim::prim_node&    node,
    std::span<const uint32_t> extra,
    prim::val_slot*           values,
    prim::step_cursor*
) noexcept {
    auto* inv = static_cast<DeoptInvocation*>(raw);
    if (!inv || !inv->ctx) return fail("missing deoptimization temporary state");
    auto*        state = &inv->state;
    const auto   op    = static_cast<prim::prim_op>(node.op);
    const size_t n     = inv->ctx->frozen_resume_g->nodes.size();
    if (op == prim::prim_op::safepoint_poll) return PyErr_CheckSignals() ? -1 : 0;
    auto rep_of = [&](uint32_t i, uint8_t bit) {
        return node.policy & bit ? prim::val_rep::obj_ref : inv->ctx->frozen_resume_g->nodes[i].rep;
    };
    if (op == prim::prim_op::box) {
        auto* x = boxed(values[node.lhs], static_cast<prim::val_rep>(node.policy));
        if (!x) return fail("unsupported boxed continuation input");
        values[id].obj_ref = reinterpret_cast<uint64_t>(x);
        return state->keep(x, values, n) ? 0 : -1;
    }
    if (op == prim::prim_op::unbox) {
        auto*   x     = reinterpret_cast<PyObject*>(values[node.lhs].obj_ref);
        int32_t error = 0;
        if (node.rep == prim::val_rep::i64)
            values[id].i64 = py_unbox_i64(reinterpret_cast<uint64_t>(x), &error);
        else if (node.rep == prim::val_rep::f64)
            values[id].f64 = py_unbox_f64(reinterpret_cast<uint64_t>(x), &error);
        else
            error = 1;
        if (error) return fail("cannot unbox continuation value");
        return 0;
    }
    if (op == prim::prim_op::call_direct) {
        if (node.rep != prim::val_rep::obj_ref || extra.empty() || extra.size() > 2)
            return fail("invalid boxed host call");
        auto* a = reinterpret_cast<PyObject*>(values[extra[0]].obj_ref);
        auto* b
            = extra.size() == 2 ? reinterpret_cast<PyObject*>(values[extra[1]].obj_ref) : nullptr;
        return assign(
                   values[id],
                   node.rep,
                   direct_call(static_cast<PyHostCallOp>(node.aux_id), a, b),
                   *state,
                   values,
                   n
               ) ?
                   0 :
                   -1;
    }
    const bool one  = op == prim::prim_op::unary || op == prim::prim_op::cast;
    const bool many = op == prim::prim_op::binary || op == prim::prim_op::divmod_floor;
    if ((!one && !many && op != prim::prim_op::compare) || node.lhs == UINT32_MAX
        || (!one && node.rhs == UINT32_MAX))
        return fail("unsupported boxed continuation primitive");
    const bool lp = node.policy & prim::HOST_PRIM_LHS_PROMOTED;
    const bool rp = node.policy & prim::HOST_PRIM_RHS_PROMOTED;
    const auto lr
        = op == prim::prim_op::cast ?
              (lp ? prim::val_rep::obj_ref : static_cast<prim::val_rep>(node.policy & 0x3Fu)) :
              rep_of(node.lhs, prim::HOST_PRIM_LHS_PROMOTED);
    const auto rr = one ? lr : rep_of(node.rhs, prim::HOST_PRIM_RHS_PROMOTED);
    const auto lv = values[node.lhs];
    const auto rv = one ? prim::val_slot{} : values[node.rhs];
    if (!lp && !rp && op == prim::prim_op::compare
        && prim::eval_prim_scalar_cmp(node, lv, rv, values[id], true))
        return 0;
    if (!lp && !rp && many && prim::eval_prim_scalar_node(node, lv, rv, values[id], true)) return 0;
    if (!lp && one && op == prim::prim_op::unary
        && prim::eval_prim_scalar_node(node, lv, rv, values[id], true))
        return 0;
    auto* a = boxed(lv, lr);
    auto* b = one ? nullptr : boxed(rv, rr);
    if (!a || (!one && !b)) {
        drop_pair(a, lr, b, rr);
        return fail_type("unsupported boxed arithmetic operand");
    }
    if (op == prim::prim_op::compare) {
        static constexpr int cmp[] = {Py_EQ, Py_NE, Py_LT, Py_LE, Py_GT, Py_GE};
        const auto           p     = static_cast<unsigned>(node.subop);
        if (p >= std::size(cmp)) {
            drop_pair(a, lr, b, rr);
            return fail("unsupported boxed comparison predicate");
        }
        const int result = PyObject_RichCompareBool(a, b, cmp[p]);
        drop(a, lr);
        drop(b, rr);
        if (result < 0) return -1;
        values[id].u64 = static_cast<uint64_t>(result);
        return 0;
    }
    auto* result = primitive_call(op, node.subop, a, b);
    drop(a, lr);
    drop(b, rr);
    if (!result) return fail("unsupported boxed continuation subop");
    if (node.rep == prim::val_rep::i64 && PyLong_CheckExact(result)) {
        int overflow = 0;
        (void)PyLong_AsLongLongAndOverflow(result, &overflow);
        if (overflow) {
            if (!state->keep(result, values, n)) return -1;
            values[id].obj_ref = reinterpret_cast<uint64_t>(result);
            return 1;
        }
    }
    return assign(values[id], node.rep, result, *state, values, n) ? 0 : -1;
}
int py_on_return(
    void*,
    std::span<const prim::val_slot> values,
    std::span<const prim::val_rep>  reps,
    uint64_t*                       out
) noexcept {
    if (PyErr_Occurred()) PyErr_Clear();
    if (values.empty() || reps.empty()) {
        *out = 0;
        return 0;
    }
    switch (reps[0]) {
    case prim::val_rep::i64: *out = py_box_i64(values[0].i64); break;
    case prim::val_rep::f64: *out = py_box_f64(values[0].f64); break;
    case prim::val_rep::bool_:
        *out = reinterpret_cast<uint64_t>(Py_NewRef(values[0].u64 ? Py_True : Py_False));
        break;
    case prim::val_rep::obj_ref:
        *out = reinterpret_cast<uint64_t>(
            Py_XNewRef(reinterpret_cast<PyObject*>(values[0].obj_ref))
        );
        break;
    default:
        *out = 0;
        PyErr_SetString(PyExc_TypeError, "unsupported continuation return representation");
        return -1;
    }
    if (!*out && !PyErr_Occurred()) PyErr_NoMemory();
    return *out ? 0 : -1;
}
int py_on_lock_cs(
    void* raw, uint16_t slot, uint64_t a, uint64_t b, prim::step_cursor* cur
) noexcept {
    auto* ctx = const_cast<PyDeoptContext*>(static_cast<DeoptInvocation*>(raw)->ctx);
    auto* mem = ctx->res_layout.cs_slot_ptr(cur->host_res_base, slot);
    if (!mem) return -1;
    py_cs_enter_slot(mem, a, b, slot);
    return 0;
}
int py_on_unlock_cs(void* raw, uint16_t slot, prim::step_cursor* cur) noexcept {
    auto* ctx = const_cast<PyDeoptContext*>(static_cast<DeoptInvocation*>(raw)->ctx);
    auto* mem = ctx->res_layout.cs_slot_ptr(cur->host_res_base, slot);
    if (!mem) return -1;
    py_cs_exit_slot(mem);
    return 0;
}
void py_on_release_span(void* raw, uint8_t slot, prim::step_cursor* cur) noexcept {
    auto* ctx = const_cast<PyDeoptContext*>(static_cast<DeoptInvocation*>(raw)->ctx);
    py_span_release_slot(ctx->res_layout.span_slot_ptr(cur->host_res_base, slot), nullptr);
}
}   // namespace

void init_small_int_cache() noexcept {
    if (small_ints[0]) return;
    for (int v = -5; v <= 256; ++v) {
        small_ints[v + 5] = PyLong_FromLong(v);
        if (!small_ints[v + 5]) {
            for (int i = 0; i < v + 5; ++i) {
                Py_DECREF(small_ints[i]);
                small_ints[i] = nullptr;
            }
            return;
        }
    }
}
uint64_t py_box_i64(int64_t v) noexcept {
    if (v >= -5 && v <= 256 && small_ints[0])
        return reinterpret_cast<uint64_t>(Py_NewRef(small_ints[v + 5]));
    return reinterpret_cast<uint64_t>(PyLong_FromLongLong(v));
}
uint64_t py_box_f64(double v) noexcept { return reinterpret_cast<uint64_t>(PyFloat_FromDouble(v)); }
int64_t  py_unbox_i64(uint64_t raw, int32_t* error) noexcept {
    auto* x        = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(raw));
    int   overflow = 0;
    if (!x || PyBool_Check(x) || !PyLong_CheckExact(x)) {
        if (error) *error = 1;
        return 0;
    }
    const auto v = PyLong_AsLongLongAndOverflow(x, &overflow);
    if (overflow || PyErr_Occurred()) {
        PyErr_Clear();
        if (error) *error = 1;
        return 0;
    }
    if (error) *error = 0;
    return static_cast<int64_t>(v);
}
double py_unbox_f64(uint64_t raw, int32_t* error) noexcept {
    auto* x = reinterpret_cast<PyObject*>(static_cast<uintptr_t>(raw));
    if (!x || !PyFloat_CheckExact(x)) {
        if (error) *error = 1;
        return 0.0;
    }
    if (error) *error = 0;
    return PyFloat_AS_DOUBLE(x);
}
#ifdef Py_GIL_DISABLED
void cs_begin(FrameCsSlot* s, uint64_t a, uint64_t b) noexcept {
    s->active = 0;
    s->kind   = 0;
    if (!b) {
        auto* cs = new (s->cs_buf) PyCriticalSection{};
        s->kind  = 1;
        PyCriticalSection_Begin(cs, reinterpret_cast<PyObject*>(static_cast<uintptr_t>(a)));
    } else {
        auto* cs = new (s->cs_buf) PyCriticalSection2{};
        s->kind  = 2;
        PyCriticalSection2_Begin(
            cs,
            reinterpret_cast<PyObject*>(static_cast<uintptr_t>(a)),
            reinterpret_cast<PyObject*>(static_cast<uintptr_t>(b))
        );
    }
    s->active = 1;
}
void cs_end(FrameCsSlot* s) noexcept {
    if (!s->active) return;
    if (s->kind == 1)
        PyCriticalSection_End(reinterpret_cast<PyCriticalSection*>(s->cs_buf));
    else if (s->kind == 2)
        PyCriticalSection2_End(reinterpret_cast<PyCriticalSection2*>(s->cs_buf));
    s->active = 0;
    s->kind   = 0;
}
#endif
void py_cs_enter_slot(void* mem, uint64_t a, uint64_t b, uint32_t) noexcept {
#ifdef Py_GIL_DISABLED
    if (mem) cs_begin(static_cast<FrameCsSlot*>(mem), a, b);
#else
    (void)mem;
    (void)a;
    (void)b;
#endif
}
void py_cs_exit_slot(void* mem) noexcept {
#ifdef Py_GIL_DISABLED
    if (mem) cs_end(static_cast<FrameCsSlot*>(mem));
#else
    (void)mem;
#endif
}
int32_t py_span_acquire_slot(void* mem, uint64_t owner, uint32_t, uint32_t req, void*) noexcept {
    if (!mem) return -1;
    auto* s   = static_cast<FrameSpanSlot*>(mem);
    s->active = 0;
    const int flags
        = PyBUF_STRIDES | PyBUF_FORMAT | ((req & V16_STREAM_READONLY) ? 0 : PyBUF_WRITABLE);
    if (PyObject_GetBuffer(
            reinterpret_cast<PyObject*>(static_cast<uintptr_t>(owner)), &s->pybuf, flags
        )
        < 0) {
        PyErr_Clear();
        return -1;
    }
    const char*  f = s->pybuf.format;
    const size_t size
        = f && f[1] == '\0' && (f[0] == 'd' || f[0] == 'f' || f[0] == 'q' || f[0] == 'l') ?
              (f[0] == 'd' || f[0] == 'q' ? 8u :
               f[0] == 'f'                ? 4u :
                                            sizeof(long)) :
              0;
    if (s->pybuf.ndim != 1 || !size || s->pybuf.itemsize != static_cast<Py_ssize_t>(size)
        || s->pybuf.len < 0 || !s->pybuf.strides) {
        PyBuffer_Release(&s->pybuf);
        PyErr_Clear();
        return -1;
    }
    const auto* base  = static_cast<const uint8_t*>(s->pybuf.buf);
    const auto  count = s->pybuf.shape ? s->pybuf.shape[0] : s->pybuf.len / s->pybuf.itemsize;
    s->view
        = {base,
           req & V16_STREAM_READONLY ? nullptr : const_cast<uint8_t*>(base),
           s->pybuf.strides[0],
           static_cast<size_t>(count),
           0,
           static_cast<uint8_t>(size),
           static_cast<uint8_t>(req),
           0,
           0};
    s->active = 1;
    return 0;
}
void py_span_release_slot(void* mem, void*) noexcept {
    if (!mem) return;
    auto* s = static_cast<FrameSpanSlot*>(mem);
    if (s->active) {
        PyBuffer_Release(&s->pybuf);
        s->active = 0;
    }
}
double stream_load(const v16_stream_view& v, size_t i) noexcept {
    double x;
    std::memcpy(&x, v.ro_base + i * v.stride, 8);
    return x;
}
void stream_store(v16_stream_view& v, size_t i, double x) noexcept {
    std::memcpy(v.rw_base + i * v.stride, &x, 8);
}
double stream_muladd(double a, double b, double c) noexcept {
    volatile double product = a * b;
    volatile double result  = product + c;
    return result;
}
int64_t stream_kernel(
    PyStreamOp op, FrameSpanSlot* a, FrameSpanSlot* b, FrameSpanSlot* out, double x, double y
) noexcept {
    const bool scale = op == PyStreamOp::ScaleBiasF64;
    if (!a || !a->active || (scale ? !out || !out->active || !out->view.rw_base : b && !b->active))
        return 0;
    auto& av = a->view;
    auto& bv = b ? b->view : a->view;
    if (av.elem_size != 8 || (!scale && b && (bv.elem_size != 8 || bv.elem_count != av.elem_count)))
        return 0;
    if (scale && (out->view.elem_size != 8 || out->view.elem_count != av.elem_count)) return 0;
    const size_t n = static_cast<size_t>(av.elem_count);
    if (scale) {
        if (av.stride == 8 && out->view.stride == 8)
            substrate::tile_kernels().scale_bias_f64(
                reinterpret_cast<double*>(out->view.rw_base),
                reinterpret_cast<const double*>(av.ro_base),
                x,
                y,
                n
            );
        else
            for (size_t i = 0; i < n; ++i)
                stream_store(out->view, i, stream_muladd(stream_load(av, i), x, y));
        return static_cast<int64_t>(n);
    }
    double result = 0.0;
    if (av.stride == 8 && (!b || bv.stride == 8)) {
        const auto* ap = reinterpret_cast<const double*>(av.ro_base);
        result = op == PyStreamOp::SumF64 ? substrate::tile_kernels().sum_f64(ap, n) :
                                            substrate::tile_kernels().dot_f64(
                                                ap, reinterpret_cast<const double*>(bv.ro_base), n
                                            );
    } else
        for (size_t i = 0; i < n; ++i)
            result += b ? stream_muladd(stream_load(av, i), stream_load(bv, i), 0.0) :
                          stream_load(av, i);
    return std::bit_cast<int64_t>(result);
}
int64_t py_stream_exec(
    uint32_t id, const uint64_t* args, uint32_t argc, uint64_t out_raw
) noexcept {
    if (!args) return 0;
    const auto op = static_cast<PyStreamOp>(id);
    if (op == PyStreamOp::ScaleBiasF64) {
        if (argc != 3) return 0;
        return stream_kernel(
            op,
            span_slot(args[0]),
            nullptr,
            span_slot(out_raw),
            std::bit_cast<double>(args[1]),
            std::bit_cast<double>(args[2])
        );
    }
    if ((op != PyStreamOp::SumF64 && op != PyStreamOp::DotF64)
        || argc != (op == PyStreamOp::SumF64 ? 1u : 2u))
        return 0;
    return stream_kernel(
        op,
        span_slot(args[0]),
        op == PyStreamOp::DotF64 ? span_slot(args[1]) : nullptr,
        nullptr,
        0.0,
        0.0
    );
}
uint32_t py_on_deopt_spill_frame(const substrate::deopt_spill_frame* frame, void* raw) noexcept {
    auto* out = frame ? static_cast<prim::prim_call_out*>(frame->call_out) : nullptr;
    auto* ctx = static_cast<PyDeoptContext*>(raw);
    if (!frame || !out || !ctx || !ctx->frozen_resume_g
        || frame->cutpoint_id >= ctx->frozen_resume_g->cutpoints.size()
        || (frame->slot_count && !frame->live_slots)) {
        set_deopt_error("invalid live-frame deoptimization metadata");
        if (out) out->status = V16_STATUS_EXC;
        return V16_STATUS_EXC;
    }
    prim::step_cursor cur{};
    cur.fault_kind     = static_cast<uint16_t>(frame->fault_kind);
    cur.host_res_base  = frame->host_res_base;
    const uint32_t hot = std::min(frame->slot_count, V16_HOT_SLOTS);
    for (uint32_t i = 0; i < hot; ++i) {
        cur.slots[i] = frame->live_slots[i];
        cur.assigned_mask_lo |= 1u << i;
    }
    std::array<prim::val_slot, V16_MAX_LOCALS - V16_HOT_SLOTS> ext{};
    std::array<uint8_t, V16_MAX_LOCALS - V16_HOT_SLOTS>        assigned{};
    if (frame->slot_count > V16_HOT_SLOTS) {
        const uint32_t n     = std::min(frame->slot_count, V16_MAX_LOCALS) - V16_HOT_SLOTS;
        cur.ext_locals       = ext.data();
        cur.ext_assigned     = assigned.data();
        cur.ext_locals_count = n;
        for (uint32_t i = 0; i < n; ++i) {
            cur.ext_locals[i]   = frame->live_slots[V16_HOT_SLOTS + i];
            cur.ext_assigned[i] = 1;
        }
    }
    DeoptInvocation   inv{ctx, {}};
    prim::resume_host host{};
    host.ctx                = &inv;
    host.entry_is_post_call = ctx->entry_is_post_call;
    host.on_lock_cs         = py_on_lock_cs;
    host.on_unlock_cs       = py_on_unlock_cs;
    host.on_release_span    = py_on_release_span;
    host.on_host_prim       = py_on_host_prim;
    host.on_return          = py_on_return;
    const auto result       = prim::resume_boxed(
        *ctx->frozen_resume_g, cur, ctx->frozen_resume_g->cutpoints[frame->cutpoint_id], host
    );
    inv.state.release();
    if (result.status == prim::resume_status::returned) {
        out->status          = V16_STATUS_BOXED;
        out->rets[0].obj_ref = result.obj_ref;
        return V16_STATUS_BOXED;
    }
    set_deopt_error("boxed continuation failed");
    out->status = V16_STATUS_EXC;
    return V16_STATUS_EXC;
}
}   // namespace v16::py
