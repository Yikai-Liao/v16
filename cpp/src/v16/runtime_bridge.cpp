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
#include "runtime/island.hpp"
#include "substrate/arch_traits.hpp"
#include "substrate/runtime/arena.hpp"
#include "vectorcall_dispatch.hpp"

namespace v16::py {
namespace {

using R  = prim::val_rep;
using Op = prim::prim_op;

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
        if (std::find(owned.begin(), owned.end(), x) != owned.end()) {
            Py_DECREF(x);
            return true;
        }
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
            owned.push_back(x);
            return true;
        } catch (...) {
            Py_DECREF(x);
            PyErr_NoMemory();
            return false;
        }
    }
    ~DeoptState() {
        for (auto* p : owned) Py_DECREF(p);
    }
};

int fail_err(PyObject* exc, const char* s) noexcept {
    if (!PyErr_Occurred()) PyErr_SetString(exc, s);
    return -1;
}

PyObject* boxed(prim::val_slot x, R r) noexcept {
    if (r == R::i64) return reinterpret_cast<PyObject*>(py_box_i64(x.i64));
    if (r == R::f64) return reinterpret_cast<PyObject*>(py_box_f64(x.f64));
    if (r == R::bool_) return Py_NewRef(x.u64 ? Py_True : Py_False);
    return r == R::obj_ref ? reinterpret_cast<PyObject*>(x.obj_ref) : nullptr;
}

struct Operand {
    PyObject* obj;
    R         rep;
    Operand(prim::val_slot v, R r) : obj(boxed(v, r)), rep(r) {}
    ~Operand() {
        if (rep != R::obj_ref) Py_XDECREF(obj);
    }
};

bool assign(
    prim::val_slot& out, R r, PyObject* x, DeoptState& st, const prim::val_slot* live, size_t n
) noexcept {
    if (!x) return false;
    if (r == R::obj_ref) {
        out.obj_ref = reinterpret_cast<uint64_t>(x);
        return st.keep(x, live, n);
    }
    int32_t err = 0;
    if (r == R::i64)
        out.i64 = py_unbox_i64(reinterpret_cast<uint64_t>(x), &err);
    else if (r == R::f64)
        out.f64 = py_unbox_f64(reinterpret_cast<uint64_t>(x), &err);
    else if (r == R::bool_ && (x == Py_True || x == Py_False))
        out.u64 = (x == Py_True);
    else
        err = 1;
    Py_DECREF(x);
    if (err) (void)fail_err(PyExc_TypeError, "boxed continuation result has wrong type");
    return err == 0;
}

PyObject* call_capi(Op op, unsigned sub, PyObject* a, PyObject* b) noexcept {
    if (op == Op::cast) {
        static constexpr UFn kCast[] = {PyNumber_Index, PyNumber_Float, nullptr, nullptr};
        return sub < std::size(kCast) && kCast[sub] ? kCast[sub](a) : nullptr;
    }
    if (op == Op::unary) return sub < std::size(kUna) ? kUna[sub](a) : nullptr;
    if (op == Op::binary) return sub < std::size(kBin) ? kBin[sub](a, b) : nullptr;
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
    const auto   op = Op(nd.op);
    const size_t n  = rg.nodes.size();
    if (op == Op::safepoint_poll) return island::handle_pending_eval() < 0 ? -1 : 0;
    if (op == Op::box) {
        auto* x = boxed(vals[nd.lhs], R(nd.policy));
        if (!x) return fail_err(PyExc_RuntimeError, "unsupported boxed continuation input");
        vals[id].obj_ref = reinterpret_cast<uint64_t>(x);
        return inv->keep(x, vals, n) ? 0 : -1;
    }
    if (op == Op::unbox) {
        int32_t err = 0;
        if (nd.rep == R::i64)
            vals[id].i64 = py_unbox_i64(vals[nd.lhs].obj_ref, &err);
        else if (nd.rep == R::f64)
            vals[id].f64 = py_unbox_f64(vals[nd.lhs].obj_ref, &err);
        else
            err = 1;
        return err ? fail_err(PyExc_RuntimeError, "cannot unbox continuation value") : 0;
    }
    const bool one  = op == Op::unary || op == Op::cast;
    const bool many = op == Op::binary || op == Op::divmod_floor;
    if ((!one && !many && op != Op::compare) || nd.lhs == UINT32_MAX
        || (!one && nd.rhs == UINT32_MAX))
        return -1;

    const bool lp = (nd.policy & prim::HOST_PRIM_LHS_PROMOTED) != 0;
    const bool rp = (nd.policy & prim::HOST_PRIM_RHS_PROMOTED) != 0;
    const auto lr
        = lp ? R::obj_ref : (op == Op::cast ? R(nd.policy & 0x3Fu) : rg.nodes[nd.lhs].rep);
    const auto rr = one ? lr : (rp ? R::obj_ref : rg.nodes[nd.rhs].rep);
    const auto lv = vals[nd.lhs], rv = one ? prim::val_slot{} : vals[nd.rhs];
    Operand    a(lv, lr), b(rv, one ? R::void_ : rr);
    if (!a.obj || (!one && !b.obj)) return fail_err(PyExc_TypeError, "unsupported boxed operand");
    if (op == Op::compare) {
        constexpr int preds[] = {Py_EQ, Py_NE, Py_LT, Py_LE, Py_GT, Py_GE};
        const int     rc      = nd.subop < std::size(preds) ?
                                    PyObject_RichCompareBool(a.obj, b.obj, preds[nd.subop]) :
                                    fail_err(PyExc_RuntimeError, "unsupported predicate");
        if (rc < 0) return -1;
        vals[id].u64 = uint64_t(rc);
        return 0;
    }
    auto* res = call_capi(op, nd.subop, a.obj, b.obj);
    if (!res) return fail_err(PyExc_RuntimeError, "unsupported boxed continuation subop");
    if (nd.rep == R::i64 && PyLong_CheckExact(res)) {
        int ovf = 0;
        (void)PyLong_AsLongLongAndOverflow(res, &ovf);
        if (ovf) {
            vals[id].obj_ref = reinterpret_cast<uint64_t>(res);
            return inv->keep(res, vals, n) ? 1 : -1;
        }
    }
    return assign(vals[id], nd.rep, res, *inv, vals, n) ? 0 : -1;
}

PyObject* box_return_slot(prim::val_slot v, R r) noexcept {
    PyObject* b
        = r == R::obj_ref ? Py_XNewRef(reinterpret_cast<PyObject*>(v.obj_ref)) : boxed(v, r);
    if (!b && !PyErr_Occurred()) PyErr_NoMemory();
    return b;
}

int py_on_return(
    void*, std::span<const prim::val_slot> vals, std::span<const R> reps, uint64_t* out
) noexcept {
    if (PyErr_Occurred()) return -1;
    *out           = 0;
    const size_t n = std::min(vals.size(), reps.size());
    if (n == 0u) return 0;
    if (n == 1u) {
        *out = reinterpret_cast<uint64_t>(box_return_slot(vals[0], reps[0]));
        return *out ? 0 : -1;
    }
    PyObject* tuple = PyTuple_New(Py_ssize_t(n));
    if (!tuple) return -1;
    for (size_t i = 0; i < n; ++i) {
        PyObject* item = box_return_slot(vals[i], reps[i]);
        if (!item) {
            Py_DECREF(tuple);
            return -1;
        }
        PyTuple_SET_ITEM(tuple, Py_ssize_t(i), item);
    }
    *out = reinterpret_cast<uint64_t>(tuple);
    return 0;
}

struct LineObsState {
    PyCodeObject*         co{nullptr};
    std::vector<uint32_t> disabled_offsets{};
    bool                  all_disabled{false};
};

prim::step_verdict on_line_step(
    void* raw, uint32_t, uint8_t, prim::prim_loc loc, const prim::step_cursor*
) noexcept {
    auto* st = static_cast<LineObsState*>(raw);
    if (!st || !st->co || st->all_disabled || loc.py_lineno == V16_NO_LINE)
        return V16_STEP_CONTINUE;
    if (std::find(st->disabled_offsets.begin(), st->disabled_offsets.end(), loc.bc_offset)
        != st->disabled_offsets.end())
        return V16_STEP_CONTINUE;
    bool disabled = false;
    if (island::fire_line_event(st->co, loc.py_lineno, disabled) < 0) return V16_STEP_ABORT;
    if (disabled) {
        try {
            st->disabled_offsets.push_back(loc.bc_offset);
        } catch (...) { st->all_disabled = true; }
    }
    return V16_STEP_CONTINUE;
}

void reclaim_deopt_ctx(void* raw) noexcept {
    if (auto* ow = static_cast<PyDeoptContext*>(raw)) {
        if (ow->pinned_const && Py_IsInitialized()) Py_DECREF(ow->pinned_const);
        if (ow->code_obj && Py_IsInitialized()) Py_DECREF(ow->code_obj);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(ow->frozen_resume_g));
        delete ow;
    }
}

}   // namespace

bool find_return_rep(const prim::prim_graph& g, R& out, uint8_t* arity_out, R* reps_out) noexcept {
    bool             found = false;
    size_t           arity = 0;
    std::array<R, 4> reps{};
    for (const auto& bb : g.blocks) {
        if (bb.insts.empty()) continue;
        const auto& t  = g.nodes[bb.insts.data[bb.insts.size - 1u]];
        const auto  op = Op(t.op);
        if (op != Op::region_jump && op != Op::region_branch) continue;
        for (unsigned a = 0; a < (op == Op::region_branch ? 2u : 1u); ++a) {
            if ((a == 0u ? t.aux_id : t.extra_u16) != prim::PRIM_RETURN_BB) continue;
            const size_t n = bb.edge_args[a].size;
            if (n == 0u || n > 4u) return false;
            std::array<R, 4> cur{};
            for (size_t i = 0; i < n; ++i) {
                const uint32_t id = bb.edge_args[a].data[i];
                if (id >= g.nodes.size()) return false;
                const R r = g.nodes[id].rep;
                if (r != R::i64 && r != R::f64 && r != R::bool_ && !(n == 1u && r == R::obj_ref))
                    return false;
                cur[i] = r;
            }
            if (found) {
                if (n != arity || cur != reps) return false;
            } else {
                arity = n;
                reps  = cur;
                out   = n > 1u ? R::obj_ref : cur[0];
                found = true;
            }
        }
    }
    if (found) {
        if (arity_out) *arity_out = uint8_t(arity);
        if (reps_out) std::copy_n(reps.data(), 4u, reps_out);
    }
    return found;
}

prim::lower_env make_py_lower_env(PyDeoptContext* ow) noexcept {
    static constexpr prim::field_desc kPyFields[] = {
        {int32_t(offsetof(PyObject, ob_type)), uint8_t(sizeof(void*)), 0, 1, 0},
    };
    prim::lower_env env{};
    env.fields = kPyFields;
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
    env.eval_breaker_addr
        = island::eval_breaker_address(env.clean_eval_breaker, &env.clean_eval_breaker_addr);
    return env;
}

// CPython owns and caches its immortal small integers; prime stdlib intrinsic identities early.
void     init_small_int_cache() noexcept { init_stdlib_intrinsics(); }
uint64_t py_box_i64(int64_t v) noexcept {
    return reinterpret_cast<uint64_t>(PyLong_FromLongLong(v));
}
uint64_t py_box_f64(double v) noexcept { return reinterpret_cast<uint64_t>(PyFloat_FromDouble(v)); }

int64_t py_unbox_i64(uint64_t raw, int32_t* err) noexcept {
    auto*      x   = reinterpret_cast<PyObject*>(uintptr_t(raw));
    int        ovf = 1;
    const auto v   = x && PyLong_CheckExact(x) ? PyLong_AsLongLongAndOverflow(x, &ovf) : 0;
    const bool bad = ovf || PyErr_Occurred();
    if (bad) PyErr_Clear();
    if (err) *err = bad;
    return bad ? 0 : int64_t(v);
}

double py_unbox_f64(uint64_t raw, int32_t* err) noexcept {
    auto*      x  = reinterpret_cast<PyObject*>(uintptr_t(raw));
    const bool ok = x && PyFloat_CheckExact(x);
    if (err) *err = !ok;
    return ok ? PyFloat_AS_DOUBLE(x) : 0.0;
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
    std::copy_n(frame->live_slots, hot, cur.slots);
    cur.assigned_mask_lo = (1u << hot) - 1;

    std::array<prim::val_slot, V16_MAX_LOCALS - V16_HOT_SLOTS> ext{};
    std::array<uint8_t, V16_MAX_LOCALS - V16_HOT_SLOTS>        asgn{};
    if (frame->slot_count > V16_HOT_SLOTS) {
        const uint32_t n     = std::min(frame->slot_count, V16_MAX_LOCALS) - V16_HOT_SLOTS;
        cur.ext_locals       = ext.data();
        cur.ext_assigned     = asgn.data();
        cur.ext_locals_count = n;
        std::copy_n(frame->live_slots + V16_HOT_SLOTS, n, ext.data());
        std::fill_n(asgn.data(), n, 1);
    }
    DeoptState        inv{ctx, {}};
    prim::resume_host host{};
    host.ctx          = &inv;
    host.on_host_prim = py_on_host_prim;
    host.on_return    = py_on_return;
    const auto&         cp = ctx->frozen_resume_g->cutpoints[frame->cutpoint_id];
    LineObsState        obs_state{ctx->code_obj};
    const bool          use_obs = ctx->code_obj && island::has_active_observation(ctx->code_obj);
    prim::step_observer obs{&obs_state, V16_STEP_LINE_CHANGE, {}, &on_line_step};
    const auto          res
        = prim::resume_boxed(*ctx->frozen_resume_g, cur, cp, host, use_obs ? &obs : nullptr);
    record_deopt_resume(res.steps, ctx->owner);
    if (res.status == prim::resume_status::returned) {
        out->rets[0].obj_ref = res.obj_ref;
        return out->status   = V16_STATUS_BOXED;
    }
    if (!PyErr_Occurred()) return out->status = V16_STATUS_DETACHED;
    return out->status = V16_STATUS_EXC;
}

bool try_compile_and_install_sig(FnMeta* meta, std::span<const R> param_reps) noexcept {
    auto* fn = meta ? meta->fn.load(std::memory_order_acquire) : nullptr;
    if (!fn || param_reps.size() >= substrate::kMaxCallArgs) return false;
    const uint64_t pkey   = pack_sig_slot_key(param_reps, R::void_);
    auto           is_rej = [&]() noexcept {
        return std::ranges::any_of(meta->rejected_param_keys, [&](const auto& s) {
            return s.load(std::memory_order_acquire) == pkey;
        });
    };
    if (is_rej() || meta->compiling.exchange(true, std::memory_order_acq_rel)) return false;
    struct Latch {
        FnMeta* m;
        ~Latch() { m->compiling.store(false, std::memory_order_release); }
    } latch{meta};
    if (is_rej()) return false;
    constexpr uint64_t kExactSigBit = UINT64_C(1) << 62;
    for (const auto& s : meta->sig_table) {
        const uint64_t k = s.key_bits.load(std::memory_order_acquire);
        if (k && (k & kExactSigBit) != 0
            && pack_sig_slot_key(param_reps, unpack_sig_slot_ret_rep(k)) == k
            && s.unit.load(std::memory_order_acquire))
            return true;
    }

    const uint64_t           epoch = meta->dep_epoch.load(std::memory_order_acquire);
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
    auto                     env = make_py_lower_env(nullptr);
    LiftOutput out    = lift_py315_to_prim(fn, param_reps, env.rc.is_free_threaded, arena);
    auto       reject = [&]() {
        rollback_acquired_watches(meta, out);
        Py_CLEAR(out.pinned_const);
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(out.frozen_resume_g));
        if (meta->dep_epoch.load(std::memory_order_acquire) != epoch) return false;
        if ((pkey & kExactSigBit) != 0) {
            for (auto& s : meta->rejected_param_keys) {
                uint64_t z = 0;
                if (s.compare_exchange_strong(z, pkey, std::memory_order_release) || z == pkey)
                    break;
            }
        }
        const bool live = std::ranges::any_of(meta->sig_table, [](const auto& s) {
            return s.unit.load(std::memory_order_acquire) != nullptr;
        });
        if (!live) invalidate_fn_meta(meta, true);
        return false;
    };
    R                ret_rep   = R::void_;
    uint8_t          ret_arity = 1u;
    std::array<R, 4> ret_reps{};
    if (out.status != LiftStatus::Ok || !out.opt_g || !out.frozen_resume_g
        || !find_return_rep(*out.opt_g, ret_rep, &ret_arity, ret_reps.data()))
        return reject();

    auto* ow = new (std::nothrow) PyDeoptContext{};
    if (!ow) return reject();
    ow->frozen_resume_g = out.frozen_resume_g;
    ow->ret_rep         = ret_rep;
    ow->ret_arity       = ret_arity;
    ow->param_arity     = uint8_t(param_reps.size());
    ow->ret_reps        = ret_reps;
    std::copy_n(param_reps.data(), param_reps.size(), ow->param_reps.data());
    ow->pinned_const = out.pinned_const;
    out.pinned_const = nullptr;
    ow->owner        = meta;
    ow->code_obj     = reinterpret_cast<PyCodeObject*>(
        Py_XNewRef(PyFunction_GetCode(reinterpret_cast<PyObject*>(fn)))
    );
    try {
        for (const auto& blk : out.opt_g->blocks)
            for (uint32_t nid : blk.insts.span())
                ow->prim_ops.push_back(out.opt_g->nodes[nid].op);
    } catch (...) {
        Py_XDECREF(ow->pinned_const);
        Py_XDECREF(ow->code_obj);
        delete ow;
        return reject();
    }
    env.deopt_ctx = ow;
    prim::lower_config cfg{};
    cfg.abi      = prim::entry_abi::prim_status_out;
    cfg.resume_g = out.frozen_resume_g;
    prim::lower_result lr{};
    auto*              unit
        = prim::compile_prim_unit(*out.opt_g, env, cfg, substrate::host_arch(), &lr, &out.metrics);
    if (!lr.ok() || !unit) {
        if (unit) substrate::release_unit_pin(unit);
        Py_XDECREF(ow->pinned_const);
        Py_XDECREF(ow->code_obj);
        delete ow;
        return reject();
    }
    unit->metrics = out.metrics;
    if (unit->metrics.hot_code_bytes == 0 && unit->code_bytes > 0)
        unit->metrics.hot_code_bytes = uint16_t(std::min<uint32_t>(unit->code_bytes, 65535u));
    unit->expected_dep_epoch = uint32_t(epoch);
    unit->reclaim_ctx        = ow;
    unit->on_reclaim         = &reclaim_deopt_ctx;
    const uint64_t skey      = pack_sig_slot_key(param_reps, ret_rep);
    auto*          key       = out.watched_builtins ? PyUnicode_InternFromString("range") : nullptr;
    DictBinding    binding{key, reinterpret_cast<PyObject*>(&PyRange_Type)};
    const bool     ok
        = (!out.watched_builtins || key) && install_sig_slot(meta, skey, unit, epoch, binding);
    Py_XDECREF(key);
    if (!ok) {
        substrate::release_unit_pin(unit);
        rollback_acquired_watches(meta, out);
        return false;
    }
    release_acquired_watches(out);
    return true;
}

}   // namespace v16::py
