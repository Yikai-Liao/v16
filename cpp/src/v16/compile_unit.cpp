// SPDX-License-Identifier: MIT
#include "compile_unit.hpp"

#include <atomic>
#include <cstdint>
#include <new>
#include <utility>

#include <dct8/lexical_arena.hpp>

#include "lift_py315.hpp"
#include "runtime_bridge.hpp"
#include "substrate/arch_traits.hpp"
#include "substrate/prim/lower.hpp"
#include "substrate/runtime/arena.hpp"
#include "vectorcall_dispatch.hpp"

namespace v16::py {
namespace {

/// Owns the frozen continuation and return representation for one compiled unit.
struct OwnedPyDeoptContext {
    PyDeoptContext ctx{};
    prim::val_rep  ret_rep{prim::val_rep::void_};
};

/// Destroy one frozen graph allocated by freeze_prim_graph.
void free_frozen_graph(const prim::prim_graph* graph) noexcept {
    prim::free_frozen_prim_graph(const_cast<prim::prim_graph*>(graph));
}

/// Reclaim a compiled unit's Python deoptimization context.
void reclaim_owned_deopt_ctx(void* raw) noexcept {
    auto* owned = static_cast<OwnedPyDeoptContext*>(raw);
    if (owned == nullptr) return;
    free_frozen_graph(owned->ctx.frozen_resume_g);
    delete owned;
}

/// Return whether a parameter key is already known to be unsupported.
bool is_rejected_param_key(const FnMeta* meta, uint64_t key) noexcept {
    for (const auto& slot : meta->rejected_param_keys)
        if (slot.load(std::memory_order_acquire) == key) return true;
    return false;
}

/// Record a rejected parameter signature for future warmup attempts.
void record_rejected_signature(FnMeta* meta, uint64_t key) noexcept {
    for (auto& rejected : meta->rejected_param_keys) {
        uint64_t empty = 0;
        if (rejected.compare_exchange_strong(empty, key, std::memory_order_release)) return;
        if (empty == key) return;
    }
}

/// Return whether any specialization slot still owns a live compiled unit.
bool has_live_slots(const FnMeta* meta) noexcept {
    for (const auto& slot : meta->sig_table)
        if (slot.unit.load(std::memory_order_acquire) != nullptr) return true;
    return false;
}

/// Find the unique scalar representation returned by a lifted graph.
bool find_return_rep(const prim::prim_graph& graph, prim::val_rep* out) noexcept {
    bool found = false;
    for (const auto& block : graph.blocks) {
        if (block.insts.empty()) continue;
        const auto& term = graph.nodes[block.insts.data[block.insts.size - 1u]];
        const auto  op   = static_cast<prim::prim_op>(term.op);
        if (op != prim::prim_op::region_jump && op != prim::prim_op::region_branch) continue;
        const unsigned arms = op == prim::prim_op::region_branch ? 2u : 1u;
        for (unsigned arm = 0; arm < arms; ++arm) {
            const auto target = arm == 0u ? term.aux_id : term.extra_u16;
            if (target != prim::PRIM_RETURN_BB) continue;
            if (block.edge_args[arm].size != 1u) return false;
            const uint32_t value_id = block.edge_args[arm].data[0];
            if (value_id >= graph.nodes.size()) return false;
            const prim::val_rep rep = graph.nodes[value_id].rep;
            if (rep != prim::val_rep::i64 && rep != prim::val_rep::f64
                && rep != prim::val_rep::bool_ && rep != prim::val_rep::obj_ref)
                return false;
            if (found && *out != rep) return false;
            *out  = rep;
            found = true;
        }
    }
    return found;
}

/// Reset the compiling latch when a compilation attempt leaves this scope.
class CompileLatch {
public:
    /// Own the compiling latch already acquired by this attempt.
    explicit CompileLatch(FnMeta* meta) noexcept : meta_(meta) {}
    /// Release the compiling latch on every exit path.
    ~CompileLatch() { meta_->compiling.store(false, std::memory_order_release); }
    CompileLatch(const CompileLatch&)            = delete;
    CompileLatch& operator=(const CompileLatch&) = delete;

private:
    FnMeta* meta_;
};

/// Lift, lower, and install one specialization without holding registry locks.
bool compile_signature(
    FnMeta* meta, std::span<const prim::val_rep> param_reps, uint64_t param_key
) noexcept {
    const uint64_t           epoch = meta->dep_epoch.load(std::memory_order_acquire);
    dct8::lexical_scope      scope;
    substrate::compile_arena arena(scope);
#ifdef Py_GIL_DISABLED
    constexpr bool is_free_threaded = true;
#else
    constexpr bool is_free_threaded = false;
#endif
    LiftOutput out    = lift_py315_to_prim(meta->fn, param_reps, is_free_threaded, arena);
    auto       reject = [&]() {
        free_frozen_graph(out.frozen_resume_g);
        out.frozen_resume_g = nullptr;
        record_rejected_signature(meta, param_key);
        if (!has_live_slots(meta)) invalidate_fn_meta(meta, true);
        return false;
    };
    if (out.status != LiftStatus::Ok || out.opt_g == nullptr || out.frozen_resume_g == nullptr)
        return reject();

    prim::val_rep ret_rep = prim::val_rep::void_;
    if (!find_return_rep(*out.opt_g, &ret_rep)) return reject();

    auto* owned = new (std::nothrow) OwnedPyDeoptContext;
    if (owned == nullptr) return reject();
    owned->ctx.frozen_resume_g = out.frozen_resume_g;
    owned->ret_rep             = ret_rep;
    owned->ctx.ret_reps        = std::span<const prim::val_rep>(&owned->ret_rep, 1u);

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
    env.deopt_ctx            = &owned->ctx;

    prim::lower_config config{};
    config.abi      = prim::entry_abi::prim_status_out;
    config.resume_g = out.frozen_resume_g;
    prim::lower_result lower{};
    auto* unit = prim::compile_prim_unit(*out.opt_g, env, config, substrate::host_arch(), &lower);
    if (!lower.ok() || unit == nullptr) {
        if (unit != nullptr) substrate::release_unit_pin(unit);
        delete owned;
        return reject();
    }
    unit->expected_dep_epoch = static_cast<uint32_t>(epoch);
    owned->ctx.res_layout    = lower.res_layout;
    unit->reclaim_ctx        = owned;
    unit->on_reclaim         = &reclaim_owned_deopt_ctx;
    if (!subscribe_dict_watch(PyFunction_GetGlobals(reinterpret_cast<PyObject*>(meta->fn)), meta)) {
        substrate::release_unit_pin(unit);
        return false;
    }
    if (out.watched_builtins && !subscribe_dict_watch(PyEval_GetBuiltins(), meta)) {
        substrate::release_unit_pin(unit);
        return false;
    }
    if (!install_sig_slot(
            meta,
            pack_sig_slot_key(param_reps, ret_rep),
            unit,
            static_cast<uint8_t>(param_reps.size()),
            1u
        )) {
        substrate::release_unit_pin(unit);
        return false;
    }
    return true;
}

}   // namespace

/// Register a Python function and configure its optional warmup override.
FnMeta* instrument_function(PyFunctionObject* fn, int32_t warmup_override) noexcept {
    auto* meta = ensure_fn_meta_fast(fn, &jit_vectorcall_meta, &py_vectorcall_trampoline);
    if (meta != nullptr && warmup_override >= 0)
        meta->warmup_override.store(warmup_override, std::memory_order_relaxed);
    set_warmup_compile_hook(&try_compile_and_install_sig);
    return meta;
}

/// Compile and install a signature, suppressing duplicate concurrent attempts.
bool try_compile_and_install_sig(FnMeta* meta, std::span<const prim::val_rep> param_reps) noexcept {
    if (meta == nullptr || meta->fn == nullptr || param_reps.size() > 8u) return false;
    const uint64_t param_key = pack_sig_slot_key(param_reps, prim::val_rep::void_);
    if (is_rejected_param_key(meta, param_key)) return false;
    if (meta->compiling.exchange(true, std::memory_order_acq_rel)) return false;
    CompileLatch latch(meta);
    if (is_rejected_param_key(meta, param_key)) return false;
    for (const auto& slot : meta->sig_table) {
        const uint64_t key = slot.key_bits.load(std::memory_order_acquire);
        if (key != 0 && pack_sig_slot_key(param_reps, unpack_sig_slot_ret_rep(key)) == key
            && slot.unit.load(std::memory_order_acquire) != nullptr)
            return true;
    }
    return compile_signature(meta, param_reps, param_key);
}

}   // namespace v16::py
