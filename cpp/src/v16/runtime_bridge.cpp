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

PyObject* small_ints[262]{};

FrameSpanSlot* span_slot(uint64_t x) noexcept {
    return reinterpret_cast<FrameSpanSlot*>(uintptr_t(x));
}

using BFn = PyObject* (*)(PyObject*, PyObject*);
using UFn = PyObject* (*)(PyObject*);
constexpr BFn kBin[]
    = {PyNumber_Add,
       PyNumber_Subtract,
       PyNumber_Multiply,
       PyNumber_TrueDivide,
       PyNumber_And,
       PyNumber_Or,
       PyNumber_Xor,
       PyNumber_Lshift,
       PyNumber_Rshift};
constexpr UFn kUna[] = {PyNumber_Negative, PyNumber_Invert, PyNumber_Absolute};

struct DeoptRuntimeState {
    std::vector<PyObject*> owned;

    bool keep(PyObject* x, const prim::val_slot* live, size_t n) noexcept {
        if (!x) return false;
        if (std::find(owned.begin(), owned.end(), x) != owned.end()) return Py_DECREF(x), true;
        if (owned.size() >= 128 && live) {
            auto out = owned.begin();
            for (auto* p : owned) {
                bool hit = false;
                for (size_t i = 0; i < n && !hit; ++i)
                    hit = (live[i].u64 == reinterpret_cast<uint64_t>(p));
                if (hit)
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

int fail_err(PyObject* exc, const char* s) noexcept {
    if (!PyErr_Occurred()) PyErr_SetString(exc, s);
    return -1;
}

PyObject* boxed(prim::val_slot x, prim::val_rep r) noexcept {
    if (r == prim::val_rep::i64) return reinterpret_cast<PyObject*>(py_box_i64(x.i64));
    if (r == prim::val_rep::f64) return reinterpret_cast<PyObject*>(py_box_f64(x.f64));
    if (r == prim::val_rep::bool_) return Py_NewRef(x.u64 ? Py_True : Py_False);
    return r == prim::val_rep::obj_ref ? reinterpret_cast<PyObject*>(x.obj_ref) : nullptr;
}

void drop(PyObject* x, prim::val_rep r) noexcept {
    if (x && r != prim::val_rep::obj_ref) Py_DECREF(x);
}

bool assign(
    prim::val_slot&       out,
    prim::val_rep         r,
    PyObject*             x,
    DeoptRuntimeState&    st,
    const prim::val_slot* live,
    size_t                n
) noexcept {
    if (!x) return false;
    if (r == prim::val_rep::obj_ref) {
        out.obj_ref = reinterpret_cast<uint64_t>(x);
        return st.keep(x, live, n);
    }
    int32_t err = 0;
    if (r == prim::val_rep::i64)
        out.i64 = py_unbox_i64(reinterpret_cast<uint64_t>(x), &err);
    else if (r == prim::val_rep::f64)
        out.f64 = py_unbox_f64(reinterpret_cast<uint64_t>(x), &err);
    else if (r == prim::val_rep::bool_ && (x == Py_True || x == Py_False))
        out.u64 = (x == Py_True);
    else
        err = 1;
    Py_DECREF(x);
    return err == 0
           || (fail_err(PyExc_TypeError, "boxed continuation result has wrong type"), false);
}

PyObject* call_capi(prim::prim_op op, unsigned sub, PyObject* a, PyObject* b) noexcept {
    if (op == prim::prim_op::cast) {
        static constexpr UFn kCast[] = {PyNumber_Index, PyNumber_Float, nullptr, nullptr};
        return sub < std::size(kCast) && kCast[sub] ? kCast[sub](a) : nullptr;
    }
    if (op == prim::prim_op::unary) return sub < std::size(kUna) ? kUna[sub](a) : nullptr;
    if (op == prim::prim_op::binary) return sub < std::size(kBin) ? kBin[sub](a, b) : nullptr;
    return prim::divmod_kind(sub) == prim::divmod_kind::floor_div ? PyNumber_FloorDivide(a, b) :
                                                                    PyNumber_Remainder(a, b);
}

int py_on_host_prim(
    void*                     raw,
    uint32_t                  id,
    const prim::prim_node&    nd,
    std::span<const uint32_t> extra,
    prim::val_slot*           vals,
    prim::step_cursor*
) noexcept {
    auto* inv = static_cast<DeoptInvocation*>(raw);
    if (!inv || !inv->ctx) return fail_err(PyExc_RuntimeError, "missing deoptimization state");
    const auto&  rg = *inv->ctx->frozen_resume_g;
    const auto   op = prim::prim_op(nd.op);
    const size_t n  = rg.nodes.size();
    if (op == prim::prim_op::safepoint_poll) return PyErr_CheckSignals() ? -1 : 0;
    if (op == prim::prim_op::box) {
        auto* x = boxed(vals[nd.lhs], prim::val_rep(nd.policy));
        if (!x) return fail_err(PyExc_RuntimeError, "unsupported boxed continuation input");
        vals[id].obj_ref = reinterpret_cast<uint64_t>(x);
        return inv->state.keep(x, vals, n) ? 0 : -1;
    }
    if (op == prim::prim_op::unbox) {
        int32_t err = 0;
        if (nd.rep == prim::val_rep::i64)
            vals[id].i64 = py_unbox_i64(vals[nd.lhs].obj_ref, &err);
        else if (nd.rep == prim::val_rep::f64)
            vals[id].f64 = py_unbox_f64(vals[nd.lhs].obj_ref, &err);
        else
            err = 1;
        return err ? fail_err(PyExc_RuntimeError, "cannot unbox continuation value") : 0;
    }
    if (op == prim::prim_op::call_direct) {
        if (nd.rep != prim::val_rep::obj_ref || extra.empty() || extra.size() > 2)
            return fail_err(PyExc_RuntimeError, "invalid boxed host call");
        auto* a = reinterpret_cast<PyObject*>(vals[extra[0]].obj_ref);
        auto* b = extra.size() == 2 ? reinterpret_cast<PyObject*>(vals[extra[1]].obj_ref) : nullptr;
        static constexpr BFn kFns[]
            = {PyNumber_Add,
               PyNumber_Subtract,
               PyNumber_Multiply,
               nullptr,
               PyNumber_FloorDivide,
               PyNumber_Remainder};
        PyObject* r
            = PyHostCallOp(nd.aux_id) == PyHostCallOp::Neg ?
                  PyNumber_Negative(a) :
                  (b && nd.aux_id < std::size(kFns) && kFns[nd.aux_id] ? kFns[nd.aux_id](a, b) :
                                                                         nullptr);
        return assign(vals[id], nd.rep, r, inv->state, vals, n) ? 0 : -1;
    }
    const bool one  = op == prim::prim_op::unary || op == prim::prim_op::cast;
    const bool many = op == prim::prim_op::binary || op == prim::prim_op::divmod_floor;
    if ((!one && !many && op != prim::prim_op::compare) || nd.lhs == UINT32_MAX
        || (!one && nd.rhs == UINT32_MAX))
        return fail_err(PyExc_RuntimeError, "unsupported boxed continuation primitive");
    const bool lp = (nd.policy & prim::HOST_PRIM_LHS_PROMOTED) != 0;
    const bool rp = (nd.policy & prim::HOST_PRIM_RHS_PROMOTED) != 0;
    const auto lr = op == prim::prim_op::cast ?
                        (lp ? prim::val_rep::obj_ref : prim::val_rep(nd.policy & 0x3Fu)) :
                        (lp ? prim::val_rep::obj_ref : rg.nodes[nd.lhs].rep);
    const auto rr = one ? lr : (rp ? prim::val_rep::obj_ref : rg.nodes[nd.rhs].rep);
    const auto lv = vals[nd.lhs], rv = one ? prim::val_slot{} : vals[nd.rhs];
    if (!lp && !rp && op == prim::prim_op::compare
        && prim::eval_prim_scalar_cmp(nd, lv, rv, vals[id], true))
        return 0;
    if (!lp && ((many && !rp) || op == prim::prim_op::unary)
        && prim::eval_prim_scalar_node(nd, lv, rv, vals[id], true))
        return 0;

    auto* a = boxed(lv, lr);
    auto* b = one ? nullptr : boxed(rv, rr);
    if (!a || (!one && !b)) {
        drop(a, lr);
        drop(b, rr);
        return fail_err(PyExc_TypeError, "unsupported boxed arithmetic operand");
    }
    if (op == prim::prim_op::compare) {
        static constexpr int kCmp[] = {Py_EQ, Py_NE, Py_LT, Py_LE, Py_GT, Py_GE};
        const int            rc     = nd.subop < std::size(kCmp) ?
                                          PyObject_RichCompareBool(a, b, kCmp[nd.subop]) :
                                          fail_err(PyExc_RuntimeError, "unsupported predicate");
        drop(a, lr);
        drop(b, rr);
        if (rc < 0) return -1;
        vals[id].u64 = uint64_t(rc);
        return 0;
    }
    auto* res = call_capi(op, nd.subop, a, b);
    drop(a, lr);
    drop(b, rr);
    if (!res) return fail_err(PyExc_RuntimeError, "unsupported boxed continuation subop");
    if (nd.rep == prim::val_rep::i64 && PyLong_CheckExact(res)) {
        int ovf = 0;
        (void)PyLong_AsLongLongAndOverflow(res, &ovf);
        if (ovf) {
            if (!inv->state.keep(res, vals, n)) return -1;
            vals[id].obj_ref = reinterpret_cast<uint64_t>(res);
            return 1;
        }
    }
    return assign(vals[id], nd.rep, res, inv->state, vals, n) ? 0 : -1;
}

int py_on_return(
    void*, std::span<const prim::val_slot> vals, std::span<const prim::val_rep> reps, uint64_t* out
) noexcept {
    if (PyErr_Occurred()) PyErr_Clear();
    if (vals.empty() || reps.empty()) {
        *out = 0;
        return 0;
    }
    PyObject* b = reps[0] == prim::val_rep::obj_ref ?
                      Py_XNewRef(reinterpret_cast<PyObject*>(vals[0].obj_ref)) :
                      boxed(vals[0], reps[0]);
    *out        = reinterpret_cast<uint64_t>(b);
    if (!*out && !PyErr_Occurred()) PyErr_NoMemory();
    return *out ? 0 : -1;
}

int py_on_lock_cs(
    void* raw, uint16_t slot, uint64_t a, uint64_t b, prim::step_cursor* cur
) noexcept {
    void* m
        = static_cast<DeoptInvocation*>(raw)->ctx->res_layout.cs_slot_ptr(cur->host_res_base, slot);
    return m ? (py_cs_enter_slot(m, a, b, slot), 0) : -1;
}
int py_on_unlock_cs(void* raw, uint16_t slot, prim::step_cursor* cur) noexcept {
    void* m
        = static_cast<DeoptInvocation*>(raw)->ctx->res_layout.cs_slot_ptr(cur->host_res_base, slot);
    return m ? (py_cs_exit_slot(m), 0) : -1;
}
void py_on_release_span(void* raw, uint8_t slot, prim::step_cursor* cur) noexcept {
    py_span_release_slot(
        static_cast<DeoptInvocation*>(raw)->ctx->res_layout.span_slot_ptr(cur->host_res_base, slot),
        nullptr
    );
}

double stream_ld(const v16_stream_view& v, size_t i) noexcept {
    double x;
    std::memcpy(&x, v.ro_base + i * v.stride, 8);
    return x;
}
double stream_fma_off(double a, double b, double c) noexcept {
    volatile double p = a * b;
    volatile double r = p + c;
    return r;
}

}   // namespace

/// Pre-populate immortal small integer cache [-5, 256].
void init_small_int_cache() noexcept {
    if (small_ints[0]) return;
    for (int v = -5; v <= 256; ++v) {
        if (!(small_ints[v + 5] = PyLong_FromLong(v))) {
            for (int i = 0; i < v + 5; ++i) Py_CLEAR(small_ints[i]);
            return;
        }
    }
}

uint64_t py_box_i64(int64_t v) noexcept {
    return (v >= -5 && v <= 256 && small_ints[0]) ?
               reinterpret_cast<uint64_t>(Py_NewRef(small_ints[v + 5])) :
               reinterpret_cast<uint64_t>(PyLong_FromLongLong(v));
}
uint64_t py_box_f64(double v) noexcept { return reinterpret_cast<uint64_t>(PyFloat_FromDouble(v)); }

int64_t py_unbox_i64(uint64_t raw, int32_t* err) noexcept {
    auto* x   = reinterpret_cast<PyObject*>(uintptr_t(raw));
    int   ovf = 0;
    if (!x || PyBool_Check(x) || !PyLong_CheckExact(x)) {
        if (err) *err = 1;
        return 0;
    }
    const auto v = PyLong_AsLongLongAndOverflow(x, &ovf);
    if (ovf || PyErr_Occurred()) {
        PyErr_Clear();
        if (err) *err = 1;
        return 0;
    }
    if (err) *err = 0;
    return int64_t(v);
}

double py_unbox_f64(uint64_t raw, int32_t* err) noexcept {
    auto* x = reinterpret_cast<PyObject*>(uintptr_t(raw));
    if (!x || !PyFloat_CheckExact(x)) {
        if (err) *err = 1;
        return 0.0;
    }
    if (err) *err = 0;
    return PyFloat_AS_DOUBLE(x);
}

void py_cs_enter_slot(void* mem, uint64_t a, uint64_t b, uint32_t) noexcept {
#ifdef Py_GIL_DISABLED
    if (!mem) return;
    auto* s   = static_cast<FrameCsSlot*>(mem);
    s->kind   = b ? 2 : 1;
    s->active = 1;
    auto* pa  = reinterpret_cast<PyObject*>(uintptr_t(a));
    if (!b)
        PyCriticalSection_Begin(new (s->cs_buf) PyCriticalSection{}, pa);
    else
        PyCriticalSection2_Begin(
            new (s->cs_buf) PyCriticalSection2{}, pa, reinterpret_cast<PyObject*>(uintptr_t(b))
        );
#else
    (void)mem;
    (void)a;
    (void)b;
#endif
}

void py_cs_exit_slot(void* mem) noexcept {
#ifdef Py_GIL_DISABLED
    if (!mem) return;
    auto* s = static_cast<FrameCsSlot*>(mem);
    if (!s->active) return;
    if (s->kind == 1)
        PyCriticalSection_End(reinterpret_cast<PyCriticalSection*>(s->cs_buf));
    else if (s->kind == 2)
        PyCriticalSection2_End(reinterpret_cast<PyCriticalSection2*>(s->cs_buf));
    s->active = s->kind = 0;
#else
    (void)mem;
#endif
}

int32_t py_span_acquire_slot(void* mem, uint64_t owner, uint32_t, uint32_t req, void*) noexcept {
    if (!mem) return -1;
    auto* s   = static_cast<FrameSpanSlot*>(mem);
    s->active = 0;
    const int fl
        = PyBUF_STRIDES | PyBUF_FORMAT | ((req & V16_STREAM_READONLY) ? 0 : PyBUF_WRITABLE);
    if (PyObject_GetBuffer(reinterpret_cast<PyObject*>(uintptr_t(owner)), &s->pybuf, fl) < 0) {
        PyErr_Clear();
        return -1;
    }
    const char*  f  = s->pybuf.format;
    const size_t sz = (f && f[1] == '\0') ?
                          (f[0] == 'd' || f[0] == 'q' ?
                               8u :
                               (f[0] == 'f' ? 4u : (f[0] == 'l' ? sizeof(long) : 0u))) :
                          0u;
    if (s->pybuf.ndim != 1 || !sz || s->pybuf.itemsize != Py_ssize_t(sz) || s->pybuf.len < 0
        || !s->pybuf.strides) {
        PyBuffer_Release(&s->pybuf);
        PyErr_Clear();
        return -1;
    }
    const auto* base = static_cast<const uint8_t*>(s->pybuf.buf);
    const auto  cnt  = s->pybuf.shape ? s->pybuf.shape[0] : s->pybuf.len / s->pybuf.itemsize;
    s->view
        = {base,
           (req & V16_STREAM_READONLY) ? nullptr : const_cast<uint8_t*>(base),
           s->pybuf.strides[0],
           size_t(cnt),
           0,
           uint8_t(sz),
           uint8_t(req),
           0,
           0};
    s->active = 1;
    return 0;
}

void py_span_release_slot(void* mem, void*) noexcept {
    if (auto* s = static_cast<FrameSpanSlot*>(mem); s && s->active) {
        PyBuffer_Release(&s->pybuf);
        s->active = 0;
    }
}

int64_t py_stream_exec(
    uint32_t id, const uint64_t* args, uint32_t argc, uint64_t out_raw
) noexcept {
    if (!args) return 0;
    const auto op    = PyStreamOp(id);
    const bool scale = op == PyStreamOp::ScaleBiasF64;
    if (scale ? argc != 3u :
                ((op != PyStreamOp::SumF64 && op != PyStreamOp::DotF64)
                 || argc != (op == PyStreamOp::SumF64 ? 1u : 2u)))
        return 0;
    FrameSpanSlot* a   = span_slot(args[0]);
    FrameSpanSlot* b   = op == PyStreamOp::DotF64 ? span_slot(args[1]) : nullptr;
    FrameSpanSlot* out = scale ? span_slot(out_raw) : nullptr;
    if (!a || !a->active || a->view.elem_size != 8
        || (b
            && (!b->active || b->view.elem_size != 8 || b->view.elem_count != a->view.elem_count)))
        return 0;
    if (scale
        && (!out || !out->active || !out->view.rw_base || out->view.elem_size != 8
            || out->view.elem_count != a->view.elem_count))
        return 0;
    const size_t n = a->view.elem_count;
    if (scale) {
        const double x = std::bit_cast<double>(args[1]), y = std::bit_cast<double>(args[2]);
        if (a->view.stride == 8 && out->view.stride == 8) {
            substrate::tile_kernels().scale_bias_f64(
                reinterpret_cast<double*>(out->view.rw_base),
                reinterpret_cast<const double*>(a->view.ro_base),
                x,
                y,
                n
            );
        } else {
            for (size_t i = 0; i < n; ++i) {
                const double r = stream_fma_off(stream_ld(a->view, i), x, y);
                std::memcpy(out->view.rw_base + i * out->view.stride, &r, 8);
            }
        }
        return int64_t(n);
    }
    double res = 0.0;
    if (a->view.stride == 8 && (!b || b->view.stride == 8)) {
        const auto* ap = reinterpret_cast<const double*>(a->view.ro_base);
        res            = b ? substrate::tile_kernels().dot_f64(
                                 ap, reinterpret_cast<const double*>(b->view.ro_base), n
                             ) :
                             substrate::tile_kernels().sum_f64(ap, n);
    } else {
        for (size_t i = 0; i < n; ++i)
            res += b ? stream_fma_off(stream_ld(a->view, i), stream_ld(b->view, i), 0.0) :
                       stream_ld(a->view, i);
    }
    return std::bit_cast<int64_t>(res);
}

uint32_t py_on_deopt_spill_frame(const substrate::deopt_spill_frame* frame, void* raw) noexcept {
    auto* out = frame ? static_cast<prim::prim_call_out*>(frame->call_out) : nullptr;
    auto* ctx = static_cast<PyDeoptContext*>(raw);
    if (!frame || !out || !ctx || !ctx->frozen_resume_g
        || frame->cutpoint_id >= ctx->frozen_resume_g->cutpoints.size()
        || (frame->slot_count && !frame->live_slots)) {
        (void)fail_err(PyExc_RuntimeError, "invalid live-frame deoptimization metadata");
        if (out) out->status = V16_STATUS_EXC;
        return V16_STATUS_EXC;
    }
    prim::step_cursor cur{};
    cur.fault_kind     = uint16_t(frame->fault_kind);
    cur.host_res_base  = frame->host_res_base;
    const uint32_t hot = std::min(frame->slot_count, V16_HOT_SLOTS);
    for (uint32_t i = 0; i < hot; ++i) {
        cur.slots[i] = frame->live_slots[i];
        cur.assigned_mask_lo |= 1u << i;
    }
    std::array<prim::val_slot, V16_MAX_LOCALS - V16_HOT_SLOTS> ext{};
    std::array<uint8_t, V16_MAX_LOCALS - V16_HOT_SLOTS>        asgn{};
    if (frame->slot_count > V16_HOT_SLOTS) {
        const uint32_t n     = std::min(frame->slot_count, V16_MAX_LOCALS) - V16_HOT_SLOTS;
        cur.ext_locals       = ext.data();
        cur.ext_assigned     = asgn.data();
        cur.ext_locals_count = n;
        for (uint32_t i = 0; i < n; ++i) {
            ext[i]  = frame->live_slots[V16_HOT_SLOTS + i];
            asgn[i] = 1;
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
    const auto res          = prim::resume_boxed(
        *ctx->frozen_resume_g, cur, ctx->frozen_resume_g->cutpoints[frame->cutpoint_id], host
    );
    inv.state.release();
    if (res.status == prim::resume_status::returned) {
        out->rets[0].obj_ref = res.obj_ref;
        return out->status   = V16_STATUS_BOXED;
    }
    (void)fail_err(PyExc_RuntimeError, "boxed continuation failed");
    return out->status = V16_STATUS_EXC;
}

}   // namespace v16::py
