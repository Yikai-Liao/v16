// SPDX-License-Identifier: MIT
#include "compile_unit.hpp"

#include <atomic>
#include <cstdint>
#include <new>

#include <dct8/lexical_arena.hpp>

#include "lift_py315.hpp"
#include "runtime_bridge.hpp"
#include "substrate/arch_traits.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/runtime/arena.hpp"
#include "vectorcall_dispatch.hpp"

namespace v16::py {
namespace {

struct OwnedPyDeoptContext {
    PyDeoptContext ctx{};
    prim::val_rep  ret_rep{prim::val_rep::void_};
};

void reclaim_owned_deopt_ctx(void* raw) noexcept {
    if (auto* ow = static_cast<OwnedPyDeoptContext*>(raw)) {
        prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(ow->ctx.frozen_resume_g));
        delete ow;
    }
}

bool is_rejected_key(const FnMeta* m, uint64_t key) noexcept {
    for (const auto& s : m->rejected_param_keys)
        if (s.load(std::memory_order_acquire) == key) return true;
    return false;
}

void record_rejected_key(FnMeta* m, uint64_t key) noexcept {
    for (auto& s : m->rejected_param_keys) {
        uint64_t zero = 0;
        if (s.compare_exchange_strong(zero, key, std::memory_order_release) || zero == key) return;
    }
}

bool find_return_rep(const prim::prim_graph& g, prim::val_rep& out) noexcept {
    bool found = false;
    for (const auto& bb : g.blocks) {
        if (bb.insts.empty()) continue;
        const auto& t  = g.nodes[bb.insts.data[bb.insts.size - 1u]];
        const auto  op = prim::prim_op(t.op);
        if (op != prim::prim_op::region_jump && op != prim::prim_op::region_branch) continue;
        const unsigned arms = op == prim::prim_op::region_branch ? 2u : 1u;
        for (unsigned a = 0; a < arms; ++a) {
            if ((a == 0u ? t.aux_id : t.extra_u16) != prim::PRIM_RETURN_BB) continue;
            if (bb.edge_args[a].size != 1u || bb.edge_args[a].data[0] >= g.nodes.size())
                return false;
            const auto r = g.nodes[bb.edge_args[a].data[0]].rep;
            if (r != prim::val_rep::i64 && r != prim::val_rep::f64 && r != prim::val_rep::bool_
                && r != prim::val_rep::obj_ref)
                return false;
            if (found && out != r) return false;
            out   = r;
            found = true;
        }
    }
    return found;
}

struct CompileLatch {
    FnMeta* m;
    ~CompileLatch() { m->compiling.store(false, std::memory_order_release); }
};

}   // namespace

/// Compile and install a signature, suppressing duplicate concurrent attempts.
bool try_compile_and_install_sig(FnMeta* meta, std::span<const prim::val_rep> param_reps) noexcept {
    if (!meta || !meta->fn || param_reps.size() > 8u) return false;
    const uint64_t pkey = pack_sig_slot_key(param_reps, prim::val_rep::void_);
    if (is_rejected_key(meta, pkey) || meta->compiling.exchange(true, std::memory_order_acq_rel))
        return false;
    CompileLatch latch{meta};
    if (is_rejected_key(meta, pkey)) return false;
    for (const auto& s : meta->sig_table) {
        const uint64_t k = s.key_bits.load(std::memory_order_acquire);
        if (k != 0 && pack_sig_slot_key(param_reps, unpack_sig_slot_ret_rep(k)) == k
            && s.unit.load(std::memory_order_acquire))
            return true;
    }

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
        record_rejected_key(meta, pkey);
        bool any_live = false;
        for (const auto& s : meta->sig_table)
            any_live = any_live || (s.unit.load(std::memory_order_acquire) != nullptr);
        if (!any_live) invalidate_fn_meta(meta, true);
        return false;
    };
    prim::val_rep ret_rep = prim::val_rep::void_;
    if (out.status != LiftStatus::Ok || !out.opt_g || !out.frozen_resume_g
        || !find_return_rep(*out.opt_g, ret_rep))
        return reject();

    auto* ow = new (std::nothrow) OwnedPyDeoptContext{};
    if (!ow) return reject();
    ow->ctx.frozen_resume_g = out.frozen_resume_g;
    ow->ret_rep             = ret_rep;
    ow->ctx.ret_reps        = {&ow->ret_rep, 1u};

    prim::lower_env env{};
    env.box_int_fn           = py_box_i64;
    env.box_f64_fn           = py_box_f64;
    env.unbox_int_fn         = py_unbox_i64;
    env.unbox_f64_fn         = py_unbox_f64;
    env.cs_slot_bytes        = sizeof(FrameCsSlot);
    env.span_slot_bytes      = sizeof(FrameSpanSlot);
    env.cs_enter_slot_fn     = py_cs_enter_slot;
    env.cs_exit_slot_fn      = py_cs_exit_slot;
    env.span_acquire_slot_fn = py_span_acquire_slot;
    env.span_release_slot_fn = py_span_release_slot;
    env.stream_exec_fn       = py_stream_exec;
    env.on_deopt_spill_frame = py_on_deopt_spill_frame;
    env.deopt_ctx            = &ow->ctx;

    prim::lower_config cfg{};
    cfg.abi      = prim::entry_abi::prim_status_out;
    cfg.resume_g = out.frozen_resume_g;
    prim::lower_result lr{};
    auto* unit = prim::compile_prim_unit(*out.opt_g, env, cfg, substrate::host_arch(), &lr);
    if (!lr.ok() || !unit) {
        if (unit) substrate::release_unit_pin(unit);
        delete ow;
        return reject();
    }
    unit->expected_dep_epoch = uint32_t(epoch);
    ow->ctx.res_layout       = lr.res_layout;
    unit->reclaim_ctx        = ow;
    unit->on_reclaim         = &reclaim_owned_deopt_ctx;
    PyObject* gdict          = PyFunction_GetGlobals(reinterpret_cast<PyObject*>(meta->fn));
    if (!subscribe_dict_watch(gdict, meta)
        || (out.watched_builtins && !subscribe_dict_watch(PyEval_GetBuiltins(), meta))
        || !install_sig_slot(
            meta, pack_sig_slot_key(param_reps, ret_rep), unit, uint8_t(param_reps.size()), 1u
        )) {
        substrate::release_unit_pin(unit);
        return false;
    }
    return true;
}

}   // namespace v16::py
