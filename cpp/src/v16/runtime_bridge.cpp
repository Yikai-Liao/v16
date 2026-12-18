// SPDX-License-Identifier: MIT
#include "runtime_bridge.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <new>
#include <span>
#include <vector>

#include <dct8/lexical_arena.hpp>

#include "lift_py315.hpp"
#include "substrate/arch_traits.hpp"
#include "substrate/prim/scalar_eval.hpp"
#include "substrate/runtime/arena.hpp"
#include "vectorcall_dispatch.hpp"

namespace v16::py {
namespace {

PyObject* small_ints[262]{};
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

void py_incref_cabi(uint64_t raw) {
    if (auto* o = reinterpret_cast<PyObject*>(uintptr_t(raw))) Py_INCREF(o);
}
void py_decref_cabi(uint64_t raw) {
    if (auto* o = reinterpret_cast<PyObject*>(uintptr_t(raw))) Py_DECREF(o);
}

struct DeoptState {
    const PyDeoptContext*  ctx;
    std::vector<PyObject*> owned;

    bool keep(PyObject* x, const prim::val_slot* live, size_t n) noexcept {
        if (!x) return false;
        if (std::find(owned.begin(), owned.end(), x) != owned.end()) return Py_DECREF(x), true;
        if (owned.size() >= 128 && live) {
            auto out = owned.begin();
            for (auto* p : owned) {
                bool hit = false;
                for (size_t i = 0; i < n && !hit; ++i)
                    hit = live[i].u64 == reinterpret_cast<uint64_t>(p);
                if (hit)
                    *out++ = p;
                else
                    Py_DECREF(p);
            }
            owned.erase(out, owned.end());
        }
        try {
            return owned.push_back(x), true;
        } catch (...) { return Py_DECREF(x), PyErr_NoMemory(), false; }
    }
    ~DeoptState() {
        for (auto* p : owned) Py_DECREF(p);
    }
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
    DeoptState&           st,
    const prim::val_slot* live,
    size_t                n
) noexcept {
    if (!x) return false;
    if (r == prim::val_rep::obj_ref)
        return out.obj_ref = reinterpret_cast<uint64_t>(x), st.keep(x, live, n);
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
    void*                  raw,
    uint32_t               id,
    const prim::prim_node& nd,
    std::span<const uint32_t>,
    prim::val_slot* vals,
    prim::step_cursor*
) noexcept {
    auto* inv = static_cast<DeoptState*>(raw);
    if (!inv || !inv->ctx) return fail_err(PyExc_RuntimeError, "missing deoptimization state");
    const auto&  rg = *inv->ctx->frozen_resume_g;
    const auto   op = prim::prim_op(nd.op);
    const size_t n  = rg.nodes.size();
    if (op == prim::prim_op::safepoint_poll) return PyErr_CheckSignals() ? -1 : 0;
    if (op == prim::prim_op::box) {
        auto* x = boxed(vals[nd.lhs], prim::val_rep(nd.policy));
        if (!x) return fail_err(PyExc_RuntimeError, "unsupported boxed continuation input");
        return vals[id].obj_ref = reinterpret_cast<uint64_t>(x), inv->keep(x, vals, n) ? 0 : -1;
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
    const bool one  = op == prim::prim_op::unary || op == prim::prim_op::cast;
    const bool many = op == prim::prim_op::binary || op == prim::prim_op::divmod_floor;
    if ((!one && !many && op != prim::prim_op::compare) || nd.lhs == UINT32_MAX
        || (!one && nd.rhs == UINT32_MAX))
        return fail_err(PyExc_RuntimeError, "unsupported boxed continuation primitive");

    const bool lp = (nd.policy & prim::HOST_PRIM_LHS_PROMOTED) != 0;
    const bool rp = (nd.policy & prim::HOST_PRIM_RHS_PROMOTED) != 0;
    const auto lr = lp ? prim::val_rep::obj_ref :
                         (op == prim::prim_op::cast ? prim::val_rep(nd.policy & 0x3Fu) :
                                                      rg.nodes[nd.lhs].rep);
    const auto rr = one ? lr : (rp ? prim::val_rep::obj_ref : rg.nodes[nd.rhs].rep);
    const auto lv = vals[nd.lhs], rv = one ? prim::val_slot{} : vals[nd.rhs];
    if (!lp && !rp && op == prim::prim_op::compare
        && prim::eval_prim_scalar_cmp(nd, lv, rv, vals[id], true))
        return 0;
    if (!lp && ((many && !rp) || op == prim::prim_op::unary)
        && prim::eval_prim_scalar_node(nd, lv, rv, vals[id], true))
        return 0;

    auto *a = boxed(lv, lr), *b = one ? nullptr : boxed(rv, rr);
    if (!a || (!one && !b))
        return drop(a, lr), drop(b, rr), fail_err(PyExc_TypeError, "unsupported boxed operand");
    if (op == prim::prim_op::compare) {
        static constexpr int kCmp[] = {Py_EQ, Py_NE, Py_LT, Py_LE, Py_GT, Py_GE};
        const int            rc     = nd.subop < std::size(kCmp) ?
                                          PyObject_RichCompareBool(a, b, kCmp[nd.subop]) :
                                          fail_err(PyExc_RuntimeError, "unsupported predicate");
        drop(a, lr), drop(b, rr);
        return rc < 0 ? -1 : (vals[id].u64 = uint64_t(rc), 0);
    }
    auto* res = call_capi(op, nd.subop, a, b);
    drop(a, lr), drop(b, rr);
    if (!res) return fail_err(PyExc_RuntimeError, "unsupported boxed continuation subop");
    if (nd.rep == prim::val_rep::i64 && PyLong_CheckExact(res)) {
        int ovf = 0;
        (void)PyLong_AsLongLongAndOverflow(res, &ovf);
        if (ovf)
            return inv->keep(res, vals, n) ?
                       (vals[id].obj_ref = reinterpret_cast<uint64_t>(res), 1) :
                       -1;
    }
    return assign(vals[id], nd.rep, res, *inv, vals, n) ? 0 : -1;
}

int py_on_return(
    void*, std::span<const prim::val_slot> vals, std::span<const prim::val_rep> reps, uint64_t* out
) noexcept {
    if (PyErr_Occurred()) PyErr_Clear();
    if (vals.empty() || reps.empty()) return *out = 0, 0;
    PyObject* b = reps[0] == prim::val_rep::obj_ref ?
                      Py_XNewRef(reinterpret_cast<PyObject*>(vals[0].obj_ref)) :
                      boxed(vals[0], reps[0]);
    *out        = reinterpret_cast<uint64_t>(b);
    if (!*out && !PyErr_Occurred()) PyErr_NoMemory();
    return *out ? 0 : -1;
}

bool range_binding_valid(PyFunctionObject* fn) noexcept {
    if (!fn->func_globals || !PyDict_CheckExact(fn->func_globals) || !fn->func_builtins
        || !PyDict_CheckExact(fn->func_builtins))
        return false;
    PyObject* rn = PyUnicode_InternFromString("range");
    if (!rn) return PyErr_Clear(), false;
    PyObject * gv = nullptr, *bv = nullptr;
    const int  grc = PyDict_GetItemRef(fn->func_globals, rn, &gv);
    const int  brc = PyDict_GetItemRef(fn->func_builtins, rn, &bv);
    const bool ok  = grc == 0 && brc == 1 && bv == reinterpret_cast<PyObject*>(&PyRange_Type);
    Py_XDECREF(gv), Py_XDECREF(bv), Py_DECREF(rn), PyErr_Clear();
    return ok;
}

void reclaim_deopt_ctx(void* raw) noexcept {
    if (auto* ow = static_cast<PyDeoptContext*>(raw)) {
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(ow->frozen_resume_g));
        delete ow;
    }
}

}   // namespace

bool find_return_rep(const prim::prim_graph& g, prim::val_rep& out) noexcept {
    bool found = false;
    for (const auto& bb : g.blocks) {
        if (bb.insts.empty()) continue;
        const auto& t  = g.nodes[bb.insts.data[bb.insts.size - 1u]];
        const auto  op = prim::prim_op(t.op);
        if (op != prim::prim_op::region_jump && op != prim::prim_op::region_branch) continue;
        for (unsigned a = 0; a < (op == prim::prim_op::region_branch ? 2u : 1u); ++a) {
            if ((a == 0u ? t.aux_id : t.extra_u16) != prim::PRIM_RETURN_BB) continue;
            if (bb.edge_args[a].size != 1u || bb.edge_args[a].data[0] >= g.nodes.size())
                return false;
            const auto r = g.nodes[bb.edge_args[a].data[0]].rep;
            if (r != prim::val_rep::i64 && r != prim::val_rep::f64 && r != prim::val_rep::bool_
                && r != prim::val_rep::obj_ref)
                return false;
            if (found && out != r) return false;
            out = r, found = true;
        }
    }
    return found;
}

prim::lower_env make_py_lower_env(PyDeoptContext* ow) noexcept {
    prim::lower_env env{};
#ifdef Py_GIL_DISABLED
    env.rc.is_free_threaded = 1u;
#endif
    env.rc.incref_cabi       = &py_incref_cabi;
    env.rc.decref_cabi       = &py_decref_cabi;
    env.box_int_fn           = py_box_i64;
    env.box_f64_fn           = py_box_f64;
    env.unbox_int_fn         = py_unbox_i64;
    env.unbox_f64_fn         = py_unbox_f64;
    env.on_deopt_spill_frame = py_on_deopt_spill_frame;
    env.deopt_ctx            = ow;
    return env;
}

void init_small_int_cache() noexcept {
    if (small_ints[0]) return;
    for (int v = -5; v <= 256; ++v)
        if (!(small_ints[v + 5] = PyLong_FromLong(v))) {
            for (int i = 0; i < v + 5; ++i) Py_CLEAR(small_ints[i]);
            return;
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
    if (!x || PyBool_Check(x) || !PyLong_CheckExact(x)) return err ? (*err = 1, 0) : 0;
    const auto v = PyLong_AsLongLongAndOverflow(x, &ovf);
    if (ovf || PyErr_Occurred()) return PyErr_Clear(), err ? (*err = 1, 0) : 0;
    if (err) *err = 0;
    return int64_t(v);
}

double py_unbox_f64(uint64_t raw, int32_t* err) noexcept {
    auto* x = reinterpret_cast<PyObject*>(uintptr_t(raw));
    if (!x || !PyFloat_CheckExact(x)) return err ? (*err = 1, 0.0) : 0.0;
    if (err) *err = 0;
    return PyFloat_AS_DOUBLE(x);
}

uint32_t py_on_deopt_spill_frame(const substrate::deopt_spill_frame* frame, void* raw) noexcept {
    auto* out = frame ? static_cast<prim::prim_call_out*>(frame->call_out) : nullptr;
    auto* ctx = static_cast<PyDeoptContext*>(raw);
    if (!frame || !out || !ctx || !ctx->frozen_resume_g
        || frame->cutpoint_id >= ctx->frozen_resume_g->cutpoints.size()
        || (frame->slot_count && !frame->live_slots)) {
        (void)fail_err(PyExc_RuntimeError, "invalid live-frame deoptimization metadata");
        return out ? (out->status = V16_STATUS_EXC) : V16_STATUS_EXC;
    }
    prim::step_cursor cur{};
    cur.fault_kind     = uint16_t(frame->fault_kind);
    cur.host_res_base  = frame->host_res_base;
    const uint32_t hot = std::min(frame->slot_count, V16_HOT_SLOTS);
    for (uint32_t i = 0; i < hot; ++i)
        cur.slots[i] = frame->live_slots[i], cur.assigned_mask_lo |= 1u << i;

    std::array<prim::val_slot, V16_MAX_LOCALS - V16_HOT_SLOTS> ext{};
    std::array<uint8_t, V16_MAX_LOCALS - V16_HOT_SLOTS>        asgn{};
    if (frame->slot_count > V16_HOT_SLOTS) {
        const uint32_t n = std::min(frame->slot_count, V16_MAX_LOCALS) - V16_HOT_SLOTS;
        cur.ext_locals = ext.data(), cur.ext_assigned = asgn.data(), cur.ext_locals_count = n;
        for (uint32_t i = 0; i < n; ++i) ext[i] = frame->live_slots[V16_HOT_SLOTS + i], asgn[i] = 1;
    }
    DeoptState        inv{ctx, {}};
    prim::resume_host host{};
    host.ctx = &inv, host.on_host_prim = py_on_host_prim, host.on_return = py_on_return;
    const auto& cp  = ctx->frozen_resume_g->cutpoints[frame->cutpoint_id];
    const auto  res = prim::resume_boxed(*ctx->frozen_resume_g, cur, cp, host);
    if (res.status == prim::resume_status::returned)
        return out->rets[0].obj_ref = res.obj_ref, out->status = V16_STATUS_BOXED;
    (void)fail_err(PyExc_RuntimeError, "boxed continuation failed");
    return out->status = V16_STATUS_EXC;
}

bool try_compile_and_install_sig(FnMeta* meta, std::span<const prim::val_rep> param_reps) noexcept {
    if (!meta || !meta->fn || param_reps.size() > 8u) return false;
    const uint64_t pkey   = pack_sig_slot_key(param_reps, prim::val_rep::void_);
    auto           is_rej = [&]() noexcept {
        return std::any_of(
            std::begin(meta->rejected_param_keys),
            std::end(meta->rejected_param_keys),
            [&](const auto& s) { return s.load(std::memory_order_acquire) == pkey; }
        );
    };
    if (is_rej() || meta->compiling.exchange(true, std::memory_order_acq_rel)) return false;
    struct Latch {
        FnMeta* m;
        ~Latch() { m->compiling.store(false, std::memory_order_release); }
    } latch{meta};
    if (is_rej()) return false;
    for (const auto& s : meta->sig_table) {
        const uint64_t k = s.key_bits.load(std::memory_order_acquire);
        if (k && pack_sig_slot_key(param_reps, unpack_sig_slot_ret_rep(k)) == k
            && s.unit.load(std::memory_order_acquire))
            return true;
    }

    PyObject* gdict  = PyFunction_GetGlobals(reinterpret_cast<PyObject*>(meta->fn));
    PyObject* bdict  = meta->fn->func_builtins;
    PyObject* ebuilt = PyEval_GetBuiltins();
    if ((gdict && PyDict_CheckExact(gdict) && !subscribe_dict_watch(gdict, meta))
        || (bdict && PyDict_CheckExact(bdict) && !subscribe_dict_watch(bdict, meta))
        || (ebuilt && ebuilt != bdict && PyDict_CheckExact(ebuilt)
            && !subscribe_dict_watch(ebuilt, meta)))
        return false;

    const uint64_t           epoch = meta->dep_epoch.load(std::memory_order_acquire);
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
#ifdef Py_GIL_DISABLED
    constexpr bool ft = true;
#else
    constexpr bool ft = false;
#endif
    LiftOutput out    = lift_py315_to_prim(meta->fn, param_reps, ft, arena);
    auto       reject = [&]() {
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));
        for (auto& s : meta->rejected_param_keys) {
            uint64_t z = 0;
            if (s.compare_exchange_strong(z, pkey, std::memory_order_release) || z == pkey) break;
        }
        const bool live = std::any_of(
            std::begin(meta->sig_table), std::end(meta->sig_table), [](const auto& s) {
                return s.unit.load(std::memory_order_acquire) != nullptr;
            }
        );
        if (!live) invalidate_fn_meta(meta, true);
        return false;
    };
    prim::val_rep ret_rep = prim::val_rep::void_;
    if (out.status != LiftStatus::Ok || !out.opt_g || !out.frozen_resume_g
        || !find_return_rep(*out.opt_g, ret_rep))
        return reject();

    auto* ow = new (std::nothrow) PyDeoptContext{out.frozen_resume_g, ret_rep};
    if (!ow) return reject();
    prim::lower_env    env = make_py_lower_env(ow);
    prim::lower_config cfg{};
    cfg.abi      = prim::entry_abi::prim_status_out;
    cfg.resume_g = out.frozen_resume_g;
    prim::lower_result lr{};
    auto* unit = prim::compile_prim_unit(*out.opt_g, env, cfg, substrate::host_arch(), &lr);
    if (!lr.ok() || !unit) {
        if (unit) substrate::release_unit_pin(unit);
        return delete ow, reject();
    }
    unit->expected_dep_epoch = uint32_t(epoch);
    unit->reclaim_ctx        = ow;
    unit->on_reclaim         = &reclaim_deopt_ctx;
    const uint64_t skey      = pack_sig_slot_key(param_reps, ret_rep);
    bool           ok        = true;
    if (gdict && bdict) {
        Py_BEGIN_CRITICAL_SECTION2(gdict, bdict);
        if (out.watched_builtins && !range_binding_valid(meta->fn)) ok = false;
        if (ok) ok = install_sig_slot(meta, skey, unit, uint8_t(param_reps.size()), 1u, epoch);
        Py_END_CRITICAL_SECTION2();
    } else {
        ok = (!out.watched_builtins || range_binding_valid(meta->fn))
             && install_sig_slot(meta, skey, unit, uint8_t(param_reps.size()), 1u, epoch);
    }
    if (!ok) {
        substrate::release_unit_pin(unit);
        return false;
    }
    return true;
}

}   // namespace v16::py
