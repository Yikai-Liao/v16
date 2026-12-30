// SPDX-License-Identifier: MIT
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <dct8/lexical_arena.hpp>

#include "../src/substrate/reg_alloc.hpp"
#include "substrate/substrate.hpp"

namespace {

using namespace v16::prim;
using v16::substrate::compile_arena;

void test_freeze_prim_graph_single_slab_zero_copy() {
    struct HostState {
        uint32_t materialized = 0;
    } state;
    static_assert(std::is_same_v<
                  decltype(freeze_prim_graph(std::declval<const prim_graph&>())),
                  const prim_graph*>);
    const prim_graph* frozen = nullptr;
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          graph(arena, 3u);
        graph_builder       builder(graph);
        builder.set_block(0u);
        const auto         answer = builder.constant<int64_t>(42);
        const val<any_rep> ret[1] = {answer};
        builder.emit_return(ret);
        assert(graph.ensure_block(1u));
        prim_node param{};
        param.op                = static_cast<uint8_t>(prim_op::constant);
        param.rep               = val_rep::i64;
        param.subop             = static_cast<uint8_t>(const_kind::block_param);
        const uint32_t param_id = graph.add_node(param, {});
        assert(param_id != UINT32_MAX);
        assert(graph.blocks[1u].params.push(arena, param_id));
        assert(graph.rep_pairs.push_back(rep_pair{param_id, answer.id}));
        assert(graph.local_events.push_back(
            local_event{UINT32_MAX, param_id, 0u, 0, 0u, local_op::load, 0u}
        ));
        assert(graph.slot_map_bytes.push_back(0u));
        const virt_obj_plan plan{7u, 0u, 0u, 0u};
        cutpoint_desc       cp{};
        cp.resume_prim_pc = 0u;
        cp.virt_obj_count = 1u;
        cp.virt_plans     = &plan;
        assert(graph.cutpoints.push_back(cp));
        assert(graph.exc_ranges.push_back(exc_range{0u, 1u, 1u, 0u, 0u, 0u}));
        frozen = freeze_prim_graph(graph);
        assert(frozen != nullptr);
    }
    assert(reinterpret_cast<uintptr_t>(frozen) % 64u == 0u);
    assert(frozen->is_frozen && !frozen->oom());
    assert(frozen->blocks[1u].params.size == 1u);
    assert(frozen->cutpoints[0].virt_plans[0].virt_obj_id == 7u);
    assert(frozen->nodes.size() > 0u);

    step_cursor cursor{};
    resume_host host{};
    host.ctx = &state;
    host.on_materialize_virt
        = [](void* ctx, const virt_obj_plan& plan, const val_slot*, uint64_t* out) noexcept -> int {
        assert(plan.virt_obj_id == 7u);
        ++static_cast<HostState*>(ctx)->materialized;
        *out = 700u;
        return 0;
    };
    host.on_return
        = [](
              void*, std::span<const val_slot> values, std::span<const val_rep>, uint64_t* out
          ) noexcept -> int {
        assert(values.size() == 1u);
        *out = static_cast<uint64_t>(values[0].i64);
        return 0;
    };
    const resume_result result = resume_boxed(*frozen, cursor, frozen->cutpoints[0], host);
    assert(result.status == resume_status::returned);
    assert(result.obj_ref == 42u);
    assert(state.materialized == 1u);
    free_frozen_prim_graph(const_cast<prim_graph*>(frozen));
}

void test_layouts_and_op_table() {
    static_assert(sizeof(v16_val_slot) == 8);
    static_assert(sizeof(prim_node) == 16);
    static_assert(alignof(prim_node) == 16);
    static_assert(sizeof(rep_pair) == 8);
    static_assert(sizeof(local_event) == 20);
    static_assert(PRIM_OP_COUNT == 32u);

    uint32_t term_mask = 0u;
    for (uint8_t code = 0; code < PRIM_OP_COUNT; code += 1u) {
        const auto  op   = static_cast<prim_op>(code);
        const char* name = prim_op_name(op);
        assert(name != nullptr && name[0] != '\0');
        assert(std::strcmp(name, "invalid_prim_op") != 0);
        if (is_terminator_op(op)) { term_mask |= (1u << code); }
    }
    const uint32_t expected_terms = (1u << static_cast<uint8_t>(prim_op::region_branch))
                                    | (1u << static_cast<uint8_t>(prim_op::region_jump))
                                    | (1u << static_cast<uint8_t>(prim_op::deopt_continue));
    assert(term_mask == expected_terms);

    size_t        visited_bytes   = 0;
    const val_rep scalar_reps[11] = {
        val_rep::bool_,
        val_rep::i8,
        val_rep::u8,
        val_rep::i16,
        val_rep::u16,
        val_rep::i32,
        val_rep::u32,
        val_rep::i64,
        val_rep::u64,
        val_rep::f32,
        val_rep::f64,
    };
    for (val_rep r : scalar_reps) {
        assert(is_scalar_rep(r));
        visited_bytes
            += visit_scalar_rep(r, []<typename T>(std::type_identity<T>) { return sizeof(T); });
    }
    assert(visited_bytes == (1u + 1u + 1u + 2u + 2u + 4u + 4u + 8u + 8u + 4u + 8u));
    assert(!is_scalar_rep(val_rep::void_));
    assert(!is_scalar_rep(val_rep::obj_ref));
}

void test_all_32_primitives_and_ieee_const_dedup() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 4u);
    graph_builder       b(g);
    b.set_block(0u);
    b.set_loc(12u, 42);

    // IEEE-754 +0.0 and -0.0 must NOT collide in const pool; identical values must dedup.
    const auto pos_zero1 = b.constant<double>(0.0);
    const auto pos_zero2 = b.constant<double>(0.0);
    const auto neg_zero  = b.constant<double>(-0.0);
    assert(g.nodes[pos_zero1.id].lhs == g.nodes[pos_zero2.id].lhs);
    assert(g.nodes[pos_zero1.id].lhs != g.nodes[neg_zero.id].lhs);

    const auto c10 = b.constant<int64_t>(10);
    const auto c3  = b.constant<int64_t>(3);
    const auto neg = b.unary<int64_t>(unary_kind::neg, c10, ovf_policy::deopt_on_ovf, 1u);
    const auto sum = b.binary<int64_t>(binary_kind::add, neg, c3, ovf_policy::deopt_on_ovf, 2u);
    const auto fdv = b.divmod_floor<int64_t>(divmod_kind::floor_div, sum, c3, 3u);
    const auto cmp = b.compare<int64_t>(cmp_pred::lt, fdv, c10);
    const auto sel = b.select<int64_t>(cmp, fdv, c10);
    assert(unpack_node_aux_u32(g.nodes[sel.id]) == cmp.id);

    prim_node wide_cond{};
    pack_node_aux_u32(wide_cond, 0x00123456u);
    assert(unpack_node_aux_u32(wide_cond) == 0x00123456u);

    const auto fval    = b.cast<double, int64_t>(cast_kind::int_to_float_ieee, sel);
    const auto boxed   = b.box<double>(fval);
    const auto unboxed = b.unbox<double>(boxed, 4u);
    assert(g.rep_pairs.size() == 1u);
    assert(g.rep_pairs[0].boxed_id == boxed.id);
    assert(g.rep_pairs[0].unboxed_id == unboxed.id);

    b.depend_watch(99u);
    b.guard_pred(cmp, 5u);
    b.guard_epoch(boxed, 2u, 77u, 6u);

    const auto cs  = b.critical_enter(boxed, {}, 0u);
    const auto fld = b.load_field<obj_ref>(boxed, 1u, mem_order::volatile_locked, cs);
    b.store_field<obj_ref>(boxed, 1u, fld, mem_order::volatile_locked, cs);
    const auto elem = b.load_indexed<obj_ref>(boxed, c3, 2u, mem_order::volatile_locked, cs);
    b.store_indexed<obj_ref>(boxed, c3, 2u, elem, mem_order::volatile_locked, cs);
    b.critical_exit(cs);

    const val<any_rep> vslots[2] = {boxed, elem};
    const auto         vobj      = b.alloc_virt(3u, vslots);
    const auto         mat       = b.commit_virt(vobj, 4u, vslots);
    const auto         retd      = b.retain_ref(mat);
    const auto         pin       = b.borrow_pin(retd, boxed);
    b.release_ref(pin);

    const auto         dcall    = b.call_direct<int64_t>(11u, vslots, 7u);
    const val<any_rep> cargs[1] = {dcall};
    const auto pcall = b.call_frame_pure<double>(0xDEADBEEFULL, pure_call_eff::pure_total, cargs);
    b.safepoint_poll(8u);

    const auto         sp      = b.span_acquire(boxed, 0u, 8u, 9u);
    const val<any_rep> sins[1] = {sp};
    const auto         sk      = b.stream_kernel<double>(1u, sins, sp);
    b.span_release(sp);

    // 2-value tuple_ret_abi return via region_jump(PRIM_RETURN_BB).
    const val<any_rep> rvals[2] = {pcall, sk};
    b.emit_return(rvals);

    b.set_block(1u);
    b.deopt_continue(10u, V16_FAULT_CALLEE_EXC);

    assert(!g.oom());
    assert(g.edge_args(0u, 0u).size() == 2u);
    assert(g.edge_args(0u, 0u)[0] == pcall.id);
    assert(g.edge_args(0u, 0u)[1] == sk.id);
}

void test_diamond_join_and_trivial_pruning() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 3u);
    slot_ssa_builder    ssa(g, 3u);

    // Entry binds slot 0 (cond_src), slot 1 (x), slot 2 (invariant y).
    ssa.begin_block(0u);
    ssa.set_loc(0u, 10);
    const auto p_flag = ssa.bind_entry_param(0u, val_rep::bool_);
    const auto p_x    = ssa.bind_entry_param(1u, val_rep::i64);
    const auto p_y    = ssa.bind_entry_param(2u, val_rep::i64);
    ssa.emit_branch(val<bool>{p_flag.id}, 1u, 2u);

    // Then block (bb1): x = x + 1; y untouched.
    ssa.begin_block(1u);
    ssa.seal_block(1u);
    ssa.set_loc(4u, 11);
    const auto x1_ld = ssa.read_local(1u, 1u, val_rep::i64);
    const auto one   = ssa.emit().constant<int64_t>(1);
    const auto x1    = ssa.emit().binary<int64_t>(binary_kind::add, val<int64_t>{x1_ld.id}, one);
    ssa.write_local(1u, 1u, x1);
    ssa.emit_jump(3u);

    // Else block (bb2): x = x + 2; y untouched.
    ssa.begin_block(2u);
    ssa.seal_block(2u);
    ssa.set_loc(8u, 13);
    const auto x2_ld = ssa.read_local(2u, 1u, val_rep::i64);
    const auto two   = ssa.emit().constant<int64_t>(2);
    const auto x2    = ssa.emit().binary<int64_t>(binary_kind::add, val<int64_t>{x2_ld.id}, two);
    ssa.write_local(2u, 1u, x2);
    ssa.emit_jump(3u);

    // Join block (bb3): read x (non-trivial join!) and read y (trivial -> pruned to p_y!).
    ssa.begin_block(3u);
    ssa.seal_block(3u);
    ssa.set_loc(12u, 14);
    const auto x_join = ssa.read_local(3u, 1u, val_rep::i64);
    const auto y_join = ssa.read_local(3u, 2u, val_rep::i64);
    const auto res    = ssa.emit().binary<int64_t>(
        binary_kind::add, val<int64_t>{x_join.id}, val<int64_t>{y_join.id}
    );
    const val<any_rep> ret[1] = {res};
    ssa.emit_return(ret);

    assert(ssa.finalize());
    // Only x needs a block parameter on bb3; invariant y must be pruned!
    assert(g.blocks[3u].params.size == 1u);
    const uint32_t x_phi = g.blocks[3u].params.data[0];
    assert(g.nodes[x_join.id].lhs == x_phi);
    assert(g.nodes[y_join.id].lhs == p_y.id);
    assert(g.edge_args(1u, 0u).size() == 1u && g.edge_args(1u, 0u)[0] == x1.id);
    assert(g.edge_args(2u, 0u).size() == 1u && g.edge_args(2u, 0u)[0] == x2.id);
    (void)p_x;
}

void test_nested_unsealed_loops_and_cascade_pruning() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 3u);
    slot_ssa_builder    ssa(g, 3u);

    // Slot 0: outer counter i; Slot 1: inner counter j; Slot 2: outer invariant inv.
    ssa.begin_block(0u);
    ssa.set_loc(0u, 20);
    const auto i0   = ssa.bind_entry_param(0u, val_rep::i64);
    const auto j0   = ssa.bind_entry_param(1u, val_rep::i64);
    const auto inv0 = ssa.bind_entry_param(2u, val_rep::i64);
    ssa.emit_jump(1u);

    // Outer loop header bb1 (unsealed while inner loop is built).
    ssa.begin_block(1u);
    ssa.set_loc(4u, 21);
    const auto i_hdr  = ssa.read_local(1u, 0u, val_rep::i64);
    const auto lim    = ssa.emit().constant<int64_t>(10);
    const auto o_cond = ssa.emit().compare<int64_t>(cmp_pred::lt, val<int64_t>{i_hdr.id}, lim);
    ssa.emit_branch(o_cond, 2u, 4u);

    // Inner loop header/body bb2 (also unsealed). Reads inv BEFORE either loop is sealed.
    ssa.begin_block(2u);
    ssa.set_loc(8u, 22);
    const auto j_hdr    = ssa.read_local(2u, 1u, val_rep::i64);
    const auto inv_read = ssa.read_local(2u, 2u, val_rep::i64);
    const auto j_next   = ssa.emit().binary<int64_t>(
        binary_kind::add, val<int64_t>{j_hdr.id}, val<int64_t>{inv_read.id}
    );
    ssa.write_local(2u, 1u, j_next);
    const auto i_cond = ssa.emit().compare<int64_t>(cmp_pred::lt, j_next, lim);
    ssa.emit_branch(i_cond, 2u, 3u);

    // Outer latch bb3: increments i, jumps back to bb1.
    ssa.begin_block(3u);
    ssa.seal_block(3u);
    ssa.set_loc(12u, 23);
    const auto one    = ssa.emit().constant<int64_t>(1);
    const auto i_next = ssa.emit().binary<int64_t>(binary_kind::add, val<int64_t>{i_hdr.id}, one);
    ssa.write_local(3u, 0u, i_next);
    ssa.emit_jump(1u);

    // Seal outer header BEFORE inner header to exercise worklist cascade!
    ssa.seal_block(1u);
    ssa.seal_block(2u);

    // Exit block bb4.
    ssa.begin_block(4u);
    ssa.seal_block(4u);
    ssa.set_loc(16u, 24);
    const auto         j_out  = ssa.read_local(4u, 1u, val_rep::i64);
    const val<any_rep> ret[1] = {j_out};
    ssa.emit_return(ret);

    assert(ssa.finalize());
    assert((g.blocks[1u].flags & PRIM_BB_LOOP_HDR) != 0u);
    assert((g.blocks[2u].flags & PRIM_BB_LOOP_HDR) != 0u);
    assert(g.nodes[inv_read.id].lhs == inv0.id);
    assert(g.blocks[1u].params.size == 2u);
    assert(g.blocks[2u].params.size == 1u);
    (void)i0;
    (void)j0;
}

void test_local_events_defer_release_and_eval_stack() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 4u);
    slot_ssa_builder    ssa(g, 4u);

    // Slots: 0 = arg a (obj_ref), 1 = flag (bool), 2 = cond local, 3 = comp var.
    ssa.begin_block(0u);
    ssa.set_loc(2u, 30);
    const auto arg_a = ssa.bind_entry_param(0u, val_rep::obj_ref);
    const auto flag  = ssa.bind_entry_param(1u, val_rep::bool_);

    // PEP 709 LOAD_FAST_AND_CLEAR on slot 3 (initially unbound -> captures unbound sentinel 0).
    const auto saved_comp = ssa.load_and_clear_local(0u, 3u);
    assert(g.nodes[saved_comp.id].subop == static_cast<uint8_t>(borrow_subop::nullable_local));

    // Python 3.14+ fused STORE_FAST_LOAD_FAST(slot 0, slot 0) with LOCAL_EV_DEFER_RELEASE.
    ssa.set_loc(6u, 31);
    const auto fresh_obj
        = ssa.emit().constant<obj_ref>(obj_ref{0x12340ULL}, borrow_kind::pinned_const);
    ssa.write_local(0u, 0u, fresh_obj, LOCAL_EV_DEFER_RELEASE);
    const auto reloaded_a = ssa.read_local(0u, 0u, val_rep::obj_ref);

    assert(g.local_events.size() == 3u);
    assert(g.local_events[0].op == local_op::load_and_clear);
    assert(g.local_events[0].at_prim_pc == saved_comp.id);
    assert(g.local_events[1].op == local_op::store);
    assert(g.local_events[1].flags == LOCAL_EV_DEFER_RELEASE);
    assert(g.local_events[1].at_prim_pc == reloaded_a.id);
    assert(g.local_events[2].op == local_op::load);
    assert(g.local_events[2].at_prim_pc == reloaded_a.id);

    ssa.emit_branch(val<bool>{flag.id}, 1u, 2u);

    ssa.begin_block(1u);
    ssa.seal_block(1u);
    ssa.set_loc(10u, 32);
    ssa.write_local(1u, 2u, reloaded_a);
    ssa.push_eval(1u, reloaded_a);
    ssa.emit_jump(3u);

    ssa.begin_block(2u);
    ssa.seal_block(2u);
    ssa.set_loc(14u, 33);
    ssa.delete_local(2u, 0u);
    ssa.push_eval(2u, arg_a);
    ssa.emit_jump(3u);

    ssa.begin_block(3u);
    ssa.seal_block(3u);
    ssa.set_loc(18u, 34);
    const auto cond_loc = ssa.read_local(3u, 2u, val_rep::obj_ref);
    const auto popped   = ssa.pop_eval(3u);
    ssa.write_local(3u, 3u, saved_comp);
    const val<any_rep> outs[2] = {cond_loc, popped};
    ssa.emit_return(outs);

    assert(ssa.finalize());
    const uint32_t slot2_phi = g.nodes[cond_loc.id].lhs;
    assert(g.nodes[slot2_phi].subop == static_cast<uint8_t>(const_kind::block_param));
    assert(ssa.eval_depth(3u) == 0u);
}

void test_mixed_rep_join_coerces_scalar_edge() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 2u);
    slot_ssa_builder    ssa(g, 2u);

    ssa.begin_block(0u);
    const auto cond = ssa.bind_entry_param(0u, val_rep::bool_);
    const auto obj0 = ssa.bind_entry_param(1u, val_rep::obj_ref);
    ssa.emit_branch(val<bool>{cond.id}, 1u, 2u);

    ssa.begin_block(1u);
    ssa.seal_block(1u);
    const auto i99 = ssa.emit().constant<int64_t>(99);
    ssa.write_local(1u, 1u, i99);
    ssa.emit_jump(3u);

    ssa.begin_block(2u);
    ssa.seal_block(2u);
    ssa.write_local(2u, 1u, obj0);
    ssa.emit_jump(3u);

    ssa.begin_block(3u);
    ssa.seal_block(3u);
    const auto         merged = ssa.read_local(3u, 1u, val_rep::obj_ref);
    const val<any_rep> ret[1] = {merged};
    ssa.emit_return(ret);

    assert(ssa.finalize());
    const uint32_t edge_val_1 = g.edge_args(1u, 0u)[0];
    assert(static_cast<prim_op>(g.nodes[edge_val_1].op) == prim_op::box);
    assert(g.nodes[edge_val_1].lhs == i99.id);
    const auto bb1_insts = g.blocks[1u].insts.span();
    assert(bb1_insts.size() >= 2u);
    assert(bb1_insts[bb1_insts.size() - 2u] == edge_val_1);
    assert(static_cast<prim_op>(g.nodes[bb1_insts.back()].op) == prim_op::region_jump);
}

void test_varint_slot_map_and_immutable_clone() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          src(arena, 2u);
    graph_builder       b(src);
    b.set_block(0u);
    const auto         c1     = b.constant<int64_t>(21);
    const auto         c2     = b.constant<int64_t>(21);
    const auto         s      = b.binary<int64_t>(binary_kind::add, c1, c2);
    const val<any_rep> ret[1] = {s};
    b.emit_return(ret);

    const slot_binding bindings[2] = {
        {20000u, 3u, val_rep::i64},
        {s.id, 15u, val_rep::obj_ref},
    };
    const uint32_t off = encode_slot_map(src, bindings);
    slot_binding   decoded[2]{};
    assert(
        decode_slot_map({src.slot_map_bytes.data(), src.slot_map_bytes.size()}, off, 2u, decoded)
    );
    assert(decoded[0].ssa_val_id == 20000u && decoded[0].slot_idx == 3u);
    assert(decoded[1].ssa_val_id == s.id && decoded[1].rep == val_rep::obj_ref);

    const size_t orig_inst_cnt = src.blocks[0u].insts.size;
    prim_graph*  opt           = project_opt_graph(src);
    assert(opt != nullptr);
    compile_metrics m{};
    assert(simplify_graph(*opt, &m));
    // Source resume_graph must stay untouched while opt_graph folds 21 + 21 -> 42.
    assert(src.blocks[0u].insts.size == orig_inst_cnt);
    assert(opt->blocks[0u].insts.size < orig_inst_cnt);
}

void test_simplify_ieee754_ovf_gvn_and_licm() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 3u);
    slot_ssa_builder    ssa(g, 3u);

    ssa.begin_block(0u);
    const auto p_int = ssa.bind_entry_param(0u, val_rep::i64);
    const auto p_flt = ssa.bind_entry_param(1u, val_rep::f64);
    const auto p_obj = ssa.bind_entry_param(2u, val_rep::obj_ref);

    // Python floor division -7 // 2 == -4 folds; INT64_MIN // -1 and x // 0 must NOT fold!
    const auto m7   = ssa.emit().constant<int64_t>(-7);
    const auto c2   = ssa.emit().constant<int64_t>(2);
    const auto q_ok = ssa.emit().divmod_floor<int64_t>(divmod_kind::floor_div, m7, c2, 1u);
    const auto imin = ssa.emit().constant<int64_t>(INT64_MIN);
    const auto m1   = ssa.emit().constant<int64_t>(-1);
    const auto q_ov = ssa.emit().divmod_floor<int64_t>(divmod_kind::floor_div, imin, m1, 2u);

    // IEEE-754: p_flt + 0.0 and p_flt == p_flt must NOT fold; p_int + 0 and unbox(box(p_flt)) DO!
    const auto fz   = ssa.emit().constant<double>(0.0);
    const auto fadd = ssa.emit().binary<double>(binary_kind::add, val<double>{p_flt.id}, fz);
    const auto feq
        = ssa.emit().compare<double>(cmp_pred::eq, val<double>{p_flt.id}, val<double>{p_flt.id});
    const auto iz   = ssa.emit().constant<int64_t>(0);
    const auto iadd = ssa.emit().binary<int64_t>(
        binary_kind::add, val<int64_t>{p_int.id}, iz, ovf_policy::deopt_on_ovf, 3u
    );
    const auto bxd  = ssa.emit().box<double>(fadd);
    const auto ubxd = ssa.emit().unbox<double>(bxd, 4u);

    // Duplicate guard_pred in bb0 -> GVN keeps only 1.
    ssa.emit().guard_pred(feq, 5u);
    ssa.emit().guard_pred(feq, 5u);
    ssa.emit_jump(1u);

    // Loop header bb1 with loop-invariant guard_epoch(p_obj) -> hoisted to preheader bb0!
    ssa.begin_block(1u);
    ssa.emit().guard_epoch(val<obj_ref>{p_obj.id}, 2u, 99u, 6u);
    const auto lcond = ssa.emit().compare<int64_t>(cmp_pred::lt, iadd, q_ok);
    ssa.emit_branch(lcond, 1u, 2u);
    ssa.seal_block(1u);

    ssa.begin_block(2u);
    ssa.seal_block(2u);
    const val<any_rep> outs[3] = {q_ov, iadd, ubxd};
    ssa.emit_return(outs);
    assert(ssa.finalize());

    compile_metrics m{};
    assert(simplify_graph(g, &m));
    assert(m.guards_hoisted_licm == 1u);
    // Out slot 1 (iadd) simplified to p_int; out slot 2 (ubxd) simplified to fadd (not p_flt!).
    assert(g.edge_args(2u, 0u)[0] == q_ov.id);
    assert(g.edge_args(2u, 0u)[1] == p_int.id);
    assert(g.edge_args(2u, 0u)[2] == fadd.id);
}

void test_sroa_virtual_aggregate_alias_and_elision() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 0u);
    graph_builder       b(g);
    b.set_block(0u);

    const auto         x0             = b.constant<int64_t>(10);
    const auto         y0             = b.constant<int64_t>(20);
    const val<any_rep> init_fields[2] = {x0, y0};
    const auto         pt             = b.alloc_virt(1u, init_fields);
    const auto         alias          = b.borrow_pin(pt);
    const auto         x1             = b.constant<int64_t>(99);
    b.store_field<int64_t>(alias, 0u, x1);
    const auto         rx     = b.load_field<int64_t>(pt, 0u);
    const auto         ry     = b.load_field<int64_t>(pt, 1u);
    const auto         sum    = b.binary<int64_t>(binary_kind::add, rx, ry);
    const val<any_rep> ret[1] = {sum};
    b.emit_return(ret);

    compile_metrics m{};
    assert(sroa_containers(g, &m));
    assert(m.virt_allocs_elided == 1u);
    assert(m.virt_commits_emitted == 0u);
    assert(g.nodes[sum.id].lhs == x1.id);
    assert(g.nodes[sum.id].rhs == y0.id);
}

void test_sroa_critical_section_elision() {
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 0u);
        graph_builder       b(g);
        b.set_block(0u);
        const auto         init      = b.constant<int64_t>(1);
        const val<any_rep> fields[1] = {init};
        const auto         obj       = b.alloc_virt(1u, fields);
        const auto         cs        = b.critical_enter(obj, {}, 0u);
        const auto locked = b.borrow_pin(obj, {}, borrow_subop::anchor, borrow_kind::locked_scope);
        const auto value  = b.constant<int64_t>(2);
        b.store_field<int64_t>(locked, 0u, value);
        const auto loaded = b.load_field<int64_t>(locked, 0u);
        b.critical_exit(cs);
        const val<any_rep> ret[1] = {loaded};
        b.emit_return(ret);

        assert(sroa_containers(g, nullptr));
        for (const auto& bb : g.blocks)
            for (uint32_t id : bb.insts.span()) {
                const auto op = static_cast<prim_op>(g.nodes[id].op);
                assert(
                    op != prim_op::alloc_virt && op != prim_op::load_field
                    && op != prim_op::store_field && op != prim_op::critical_enter
                    && op != prim_op::critical_exit && op != prim_op::borrow_pin
                );
            }
        assert(materialize_ownership(g, true, nullptr));
        assert(verify_graph(g, nullptr, true).ok());
    }
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 0u);
        graph_builder       b(g);
        b.set_block(0u);
        const auto         init      = b.constant<int64_t>(1);
        const val<any_rep> fields[1] = {init};
        const auto         obj       = b.alloc_virt(1u, fields);
        const auto         committed = b.commit_virt(obj, 1u, fields);
        const auto         cs        = b.critical_enter(committed, {}, 1u);
        b.critical_exit(cs);
        const val<any_rep> ret[1] = {committed};
        b.emit_return(ret);
        assert(sroa_containers(g, nullptr));
        bool enter = false, exit = false;
        for (const auto& bb : g.blocks)
            for (uint32_t id : bb.insts.span()) {
                const auto op = static_cast<prim_op>(g.nodes[id].op);
                enter |= op == prim_op::critical_enter;
                exit |= op == prim_op::critical_exit;
            }
        assert(enter && exit);
        assert(materialize_ownership(g, true, nullptr));
        assert(verify_graph(g, nullptr, true).ok());
    }
}

void test_ownership_join_aliasing_store_and_multi_return() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 4u);
    slot_ssa_builder    ssa(g, 4u);

    // Mirrors the ownership join oracle:
    // saved = left[0] if use_slot else repl; right[0] = repl; return (saved, saved)
    ssa.begin_block(0u);
    const auto left     = ssa.bind_entry_param(0u, val_rep::obj_ref);
    const auto right    = ssa.bind_entry_param(1u, val_rep::obj_ref);
    const auto repl     = ssa.bind_entry_param(2u, val_rep::obj_ref);
    const auto use_slot = ssa.bind_entry_param(3u, val_rep::bool_);
    g.nodes[repl.id].policy |= MEM_PROVEN_ATOMIC_LEAF;
    ssa.emit_branch(val<bool>{use_slot.id}, 1u, 2u);

    // bb1: critical section around left[0] load, then unlock before jumping to join bb3.
    ssa.begin_block(1u);
    ssa.seal_block(1u);
    const auto cs1  = ssa.emit().critical_enter(val<obj_ref>{left.id}, {}, 0u);
    const auto idx0 = ssa.emit().constant<int64_t>(0);
    const auto elem
        = ssa.emit().load_indexed<obj_ref>(left, idx0, 1u, mem_order::volatile_locked, cs1);
    g.nodes[elem.id].policy |= MEM_PROVEN_ATOMIC_LEAF;
    ssa.emit().critical_exit(cs1);
    ssa.push_eval(1u, elem);
    ssa.emit_jump(3u);

    // bb2: selects repl (call_arg).
    ssa.begin_block(2u);
    ssa.seal_block(2u);
    ssa.push_eval(2u, repl);
    ssa.emit_jump(3u);

    // bb3: joins saved, overwrites right[0] = repl under critical section, returns (saved, saved).
    ssa.begin_block(3u);
    ssa.seal_block(3u);
    const auto saved = ssa.pop_eval(3u);
    const auto cs3   = ssa.emit().critical_enter(val<obj_ref>{right.id}, {}, 0u);
    ssa.emit().store_indexed<obj_ref>(
        right, idx0, 1u, val<obj_ref>{repl.id}, mem_order::volatile_locked, cs3
    );
    // Mark pre-checked atomic-leaf slot overwrite per Theorem 2.
    g.nodes[g.blocks[3u].insts.data[g.blocks[3u].insts.size - 1u]].policy |= MEM_PROVEN_ATOMIC_LEAF;
    ssa.emit().critical_exit(cs3);
    const val<any_rep> pair_ret[2] = {saved, saved};
    ssa.emit_return(pair_ret);
    assert(ssa.finalize());

    // Unmaterialized graph MUST fail verify_graph (locked_scope escape & double-move).
    const verify_report bad_rep = verify_graph(g, nullptr, true);
    assert(!bad_rep.ok());

    compile_metrics m{};
    assert(materialize_ownership(g, true, &m));
    // Verify retain_ref in bb1 was placed BEFORE critical_exit (under lock protection)!
    const auto bb1_ops  = g.blocks[1u].insts.span();
    uint32_t   ret_pos  = UINT32_MAX;
    uint32_t   exit_pos = UINT32_MAX;
    for (uint32_t i = 0; i < bb1_ops.size(); i += 1u) {
        const auto op = static_cast<prim_op>(g.nodes[bb1_ops[i]].op);
        if (op == prim_op::retain_ref) ret_pos = i;
        if (op == prim_op::critical_exit) exit_pos = i;
    }
    assert(ret_pos < exit_pos);
    // Verify return (saved, saved) now carries two distinct +1 handles and passes verify_graph!
    assert(g.edge_args(3u, 0u)[0] != g.edge_args(3u, 0u)[1]);
    const verify_report ok_rep = verify_graph(g, nullptr, true);
    assert(ok_rep.ok());
}

void test_verify_graph_negative_controls() {
    // 1. Post-effect non-leaf release_ref -> post_effect_may_run_py.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);
        ssa.begin_block(0u);
        const val<obj_ref> obj{ssa.bind_entry_param(0u, val_rep::obj_ref).id};
        const auto         unk = ssa.bind_entry_param(1u, val_rep::obj_ref);
        const auto         v1  = ssa.emit().constant<int64_t>(5);
        ssa.emit().store_field<int64_t>(val<obj_ref>{obj.id}, 0u, v1);
        ssa.emit().release_ref(val<obj_ref>{unk.id});
        ssa.emit_return();
        assert(ssa.finalize());
        assert(verify_graph(g).err == verify_err::post_effect_may_run_py);
    }
    // 2. Non-monotone post-effect cutpoint & split DEFER_RELEASE -> exit_coords_non_monotone.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);
        ssa.begin_block(0u);
        const auto obj = ssa.bind_entry_param(0u, val_rep::obj_ref);
        ssa.write_local(0u, 1u, obj, LOCAL_EV_DEFER_RELEASE);
        const auto    ld = ssa.read_local(0u, 1u, val_rep::obj_ref);
        cutpoint_desc cp{};
        cp.cutpoint_id    = 0u;
        cp.resume_prim_pc = ld.id;
        cp.resume_ev_idx  = 1u;   // Splits store(DEFER_RELEASE) at ev 0 and load at ev 1!
        (void)g.cutpoints.push_back(cp);
        const auto ctrue = ssa.emit().constant<bool>(true);
        ssa.emit().guard_pred(ctrue, 0u);
        ssa.emit_return();
        assert(ssa.finalize());
        assert(verify_graph(g, &g).err == verify_err::exit_coords_non_monotone);
    }
    // 3. Dereferencing nullable load_and_clear local -> unproved_null_deref.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const auto         maybe_null = ssa.load_and_clear_local(0u, 0u);
        const auto         bad        = ssa.emit().unbox<int64_t>(maybe_null, 0u);
        const val<any_rep> ret[1]     = {bad};
        ssa.emit_return(ret);
        assert(ssa.finalize());
        assert(verify_graph(g).err == verify_err::unproved_null_deref);
    }
}

struct mock_host_state {
    uint16_t unlocked_cs[8]{};
    uint32_t unlocked_cnt = 0u;
    uint32_t span_rel_cnt[4]{};
    uint32_t virt_mat_cnt = 0u;
    uint32_t callee_runs  = 0u;
    uint32_t unhandled_bc = UINT32_MAX;
    uint32_t line_events  = 0u;
    uint32_t abort_after  = UINT32_MAX;
};

int mock_unlock_cs(void* ctx, uint16_t slot, step_cursor*) {
    auto* st = static_cast<mock_host_state*>(ctx);
    if (st->unlocked_cnt < 8u) {
        st->unlocked_cs[st->unlocked_cnt] = slot;
        st->unlocked_cnt += 1u;
    }
    return 0;
}

void mock_release_span(void* ctx, uint8_t slot, step_cursor*) {
    auto* st = static_cast<mock_host_state*>(ctx);
    if (slot < 4u) st->span_rel_cnt[slot] += 1u;
}

int mock_mat_virt(void* ctx, const virt_obj_plan& p, const val_slot*, uint64_t* out_obj) {
    auto* st = static_cast<mock_host_state*>(ctx);
    st->virt_mat_cnt += 1u;
    *out_obj = 0xABC000ULL + p.virt_obj_id;
    return 0;
}

int mock_host_prim(
    void*            ctx,
    uint32_t         node_id,
    const prim_node& n,
    std::span<const uint32_t>,
    val_slot* ssa_vals,
    step_cursor*
) {
    auto* st = static_cast<mock_host_state*>(ctx);
    if (static_cast<prim_op>(n.op) == prim_op::call_direct) {
        st->callee_runs += 1u;
        return -1;
    }
    ssa_vals[node_id].u64 = 777ULL;
    return 0;
}

int mock_unhandled(void* ctx, uint32_t bc_off) {
    auto* st         = static_cast<mock_host_state*>(ctx);
    st->unhandled_bc = bc_off;
    return 0;
}

step_verdict mock_step_obs(void* ctx, uint32_t, uint8_t, prim_loc, const step_cursor*) {
    auto* st = static_cast<mock_host_state*>(ctx);
    st->line_events += 1u;
    if (st->line_events >= st->abort_after) return V16_STEP_ABORT;
    return V16_STEP_CONTINUE;
}

void test_resume_boxed_lifo_cs_span_guard_and_swap_loop() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 0u);
    graph_builder       b(g);

    // bb0: span_release(sp0), then jump to single-line swap loop bb1(a=10, b=20, k=3).
    b.set_block(0u);
    b.set_loc(0u, 50);
    const auto dummy_owner = b.constant<obj_ref>(obj_ref{0x900ULL}, borrow_kind::pinned_const);
    const auto sp0         = b.span_acquire(dummy_owner, 0u, 8u, 0u);
    const auto vobj        = b.alloc_virt(1u, {});
    const auto v_alias     = b.borrow_pin(vobj);
    const auto same_id     = b.compare<obj_ref>(cmp_pred::eq, vobj, v_alias);
    b.guard_pred(same_id, 0u);
    b.span_release(sp0);
    const auto         a0           = b.constant<int64_t>(10);
    const auto         b0           = b.constant<int64_t>(20);
    const auto         k0           = b.constant<int64_t>(3);
    const val<any_rep> init_args[3] = {a0, b0, k0};
    b.region_jump(1u, init_args);

    // bb1: single-line loop (line 60) swapping (a, b) = (b, a) for k trips!
    assert(g.ensure_block(1u));
    auto mk_p = [&](uint16_t idx) -> val<int64_t> {
        prim_node pn{};
        pn.op             = static_cast<uint8_t>(prim_op::constant);
        pn.rep            = val_rep::i64;
        pn.subop          = static_cast<uint8_t>(const_kind::block_param);
        pn.aux_id         = 1u;
        pn.extra_u16      = idx;
        const uint32_t id = g.add_node(pn, {4u, 60});
        (void)g.blocks[1u].params.push(arena, id);
        return {id};
    };
    const auto pa = mk_p(0u);
    const auto pb = mk_p(1u);
    const auto pk = mk_p(2u);

    b.set_block(1u);
    b.set_loc(4u, 60);
    const auto         zero         = b.constant<int64_t>(0);
    const auto         one          = b.constant<int64_t>(1);
    const auto         kn           = b.binary<int64_t>(binary_kind::sub, pk, one);
    const auto         more         = b.compare<int64_t>(cmp_pred::gt, kn, zero);
    const val<any_rep> back_args[3] = {pb, pa, kn};
    const val<any_rep> exit_args[1] = {pb};
    assert(g.ensure_block(2u));
    prim_node p_out_n{};
    p_out_n.op           = static_cast<uint8_t>(prim_op::constant);
    p_out_n.rep          = val_rep::i64;
    p_out_n.subop        = static_cast<uint8_t>(const_kind::block_param);
    p_out_n.aux_id       = 2u;
    const uint32_t p_out = g.add_node(p_out_n, {12u, 61});
    (void)g.blocks[2u].params.push(arena, p_out);
    b.region_branch(more, 1u, 2u, back_args, exit_args);

    b.set_block(2u);
    b.set_loc(12u, 61);
    const val<any_rep> rvals[1] = {val<any_rep>{p_out}};
    b.emit_return(rvals);

    // Resume right at guard_pred(same_id) (after span_acquire & alloc_virt ran natively).
    const slot_binding  sb[1]  = {{sp0.id, 0u, val_rep::span_view}};
    const uint32_t      sm_off = encode_slot_map(g, sb);
    const virt_obj_plan vp[2]  = {{0u, 1u, 0u, 0u}, {0u, 1u, 0u, 0u}};
    cutpoint_desc       cp{};
    cp.cutpoint_id      = 0u;
    cp.resume_prim_pc   = same_id.id;
    cp.active_cs_mask   = (1u << 1u) | (1u << 4u);
    cp.active_span_mask = (1u << 0u) | (1u << 2u);
    cp.slot_map_offset  = sm_off;
    cp.slot_count       = 1u;
    cp.virt_obj_count   = 2u;
    cp.virt_plans       = vp;

    step_cursor cur{};
    cur.slots[0].u64 = 0ULL;   // sp0 holds stream slot 0

    mock_host_state st{};
    resume_host     host{};
    host.ctx                 = &st;
    host.on_unlock_cs        = mock_unlock_cs;
    host.on_release_span     = mock_release_span;
    host.on_materialize_virt = mock_mat_virt;
    host.on_host_prim        = mock_host_prim;
    host.on_unhandled_exc    = mock_unhandled;

    step_observer obs{};
    obs.ctx         = &st;
    obs.granularity = V16_STEP_LINE_CHANGE;
    obs.on_step     = mock_step_obs;

    const resume_result rr = resume_boxed(g, cur, cp, host, &obs);
    assert(rr.status == resume_status::returned);
    // 3 swap trips starting (a=10, b=20):
    // trip 1 (k=2): (20, 10); trip 2 (k=1): (10, 20); trip 3 (k=0) exits with pb of trip 3 = 20!
    assert(rr.obj_ref == 20ULL);
    // Critical sections unlocked in LIFO order: slot 4 first, then slot 1!
    assert(st.unlocked_cnt == 2u && st.unlocked_cs[0] == 4u && st.unlocked_cs[1] == 1u);
    // Stream 0 released once by span_release; stream 2 released once by ~span_guard!
    assert(st.span_rel_cnt[0] == 1u && st.span_rel_cnt[2] == 1u);
    // Duplicate virt_obj_id 0 plan materialized strictly once!
    assert(st.virt_mat_cnt == 1u);
    // Line observer fired on line 50, each of 3 single-line loop iterations on line 60, and 61!
    assert(st.line_events == 5u);
}

void test_cs_out_of_order_lifo_and_ft_suspend() {
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 0u);
        graph_builder       b(g);
        b.set_block(0u);
        const auto obj = b.constant<obj_ref>(obj_ref{0x900ULL}, borrow_kind::pinned_const);
        (void)b.critical_enter(obj, {}, 2u);
        (void)b.critical_enter(obj, {}, 1u);
        const auto no = b.constant<bool>(false);
        b.guard_pred(no, 0u);
        b.emit_return();
        cutpoint_desc cp{};
        cp.resume_prim_pc = obj.id;
        cp.active_cs_mask = 0u;
        assert(g.cutpoints.push_back(cp));
        mock_host_state st{};
        resume_host     host{};
        host.ctx          = &st;
        host.on_unlock_cs = mock_unlock_cs;
        step_cursor cur{};
        (void)resume_boxed(g, cur, cp, host, nullptr);
        assert(st.unlocked_cnt == 2u && st.unlocked_cs[0] == 1u && st.unlocked_cs[1] == 2u);
    }
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const val<obj_ref> obj{ssa.bind_entry_param(0u, val_rep::obj_ref).id};
        const auto         cs = ssa.emit().critical_enter(obj, {}, 0u);
        const auto         locked
            = ssa.emit().borrow_pin(obj, {}, borrow_subop::anchor, borrow_kind::locked_scope);
        ssa.emit().release_ref(obj);
        (void)ssa.emit().compare<obj_ref>(cmp_pred::eq, locked, obj);
        ssa.emit().critical_exit(cs);
        ssa.emit_return();
        assert(ssa.finalize());
        assert(verify_graph(g, nullptr, true).err != verify_err::ok);
    }
}

void test_resume_boxed_exc_range_and_callee_exc() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 1u);
    slot_ssa_builder    ssa(g, 1u);

    // bb0 (bc 10..20): call_direct at bc 14 covered by exc_range [10, 20) -> handler bb1!
    ssa.begin_block(0u);
    ssa.set_loc(14u, 70);
    const auto         call_res = ssa.emit().call_direct<int64_t>(0u, {}, 0u);
    const val<any_rep> r0[1]    = {call_res};
    ssa.emit_return(r0);

    // Handler bb1 returns recovery sentinel 999.
    ssa.begin_block(1u);
    ssa.seal_block(1u);
    ssa.set_loc(24u, 72);
    const auto         rec   = ssa.emit().constant<int64_t>(999);
    const val<any_rep> r1[1] = {rec};
    ssa.emit_return(r1);
    assert(ssa.finalize());

    exc_range er{};
    er.start_bc_offset = 10u;
    er.end_bc_offset   = 20u;
    er.handler_bb_id   = 1u;
    (void)g.exc_ranges.push_back(er);

    cutpoint_desc cp{};
    cp.resume_prim_pc   = call_res.id;
    cp.bc_offset        = 14u;
    cp.active_span_mask = (1u << 1u);

    step_cursor cur{};
    cur.fault_kind = V16_FAULT_CALLEE_EXC;

    mock_host_state st{};
    resume_host     host{};
    host.ctx             = &st;
    host.on_release_span = mock_release_span;
    host.on_host_prim    = mock_host_prim;

    const resume_result rr = resume_boxed(g, cur, cp, host, nullptr);
    assert(rr.status == resume_status::returned && rr.obj_ref == 999ULL);
    assert(st.callee_runs == 0u);
    assert(st.span_rel_cnt[1] == 1u);
}

struct ovf_deopt_ctx {
    const prim_graph* resume_g    = nullptr;
    uint32_t          deopt_calls = 0;
    uint32_t          last_cp     = UINT32_MAX;
    uint32_t          last_fault  = UINT32_MAX;
    uint64_t          resumed_u64 = 0;
};

int ovf_host_prim_cb(
    void*            raw_ctx,
    uint32_t         node_id,
    const prim_node& node,
    std::span<const uint32_t>,
    val_slot* ssa_vals,
    step_cursor*
) noexcept {
    (void)raw_ctx;
    if (static_cast<prim_op>(node.op) == prim_op::binary
        && static_cast<binary_kind>(node.subop) == binary_kind::add) {
        const uint64_t ua = static_cast<uint64_t>(ssa_vals[node.lhs].i64);
        const uint64_t ub = static_cast<uint64_t>(ssa_vals[node.rhs].i64);
        // Wrap or widen into unsigned 64-bit space to simulate big-int promotion in stepper.
        ssa_vals[node_id].u64 = ua + ub;
        return 0;
    }
    return -1;
}

int ovf_return_cb(
    void*, std::span<const val_slot> ret_vals, std::span<const val_rep>, uint64_t* out_obj
) noexcept {
    assert(ret_vals.size() == 1u);
    *out_obj = ret_vals[0].u64;
    return 0;
}

uint32_t on_loop_ovf_spill(const v16::substrate::deopt_spill_frame* f, void* raw_ctx) noexcept {
    const uint32_t  cp_id = f->cutpoint_id, fault_kind = f->fault_kind, slot_count = f->slot_count;
    const val_slot* live_slots = f->live_slots;
    auto*           dctx       = static_cast<ovf_deopt_ctx*>(raw_ctx);
    dctx->deopt_calls += 1u;
    dctx->last_cp    = cp_id;
    dctx->last_fault = fault_kind;
    assert(dctx->resume_g != nullptr && cp_id < dctx->resume_g->cutpoints.size());

    step_cursor cur{};
    cur.fault_kind        = static_cast<uint16_t>(fault_kind);
    const uint32_t copy_n = slot_count < V16_HOT_SLOTS ? slot_count : V16_HOT_SLOTS;
    if (copy_n > 0u && live_slots != nullptr) {
        std::memcpy(cur.slots, live_slots, copy_n * sizeof(val_slot));
    }

    resume_host host{};
    host.ctx          = dctx;
    host.on_host_prim = ovf_host_prim_cb;
    host.on_return    = ovf_return_cb;
    const resume_result rr
        = resume_boxed(*dctx->resume_g, cur, dctx->resume_g->cutpoints[cp_id], host, nullptr);
    assert(rr.status == resume_status::returned);
    dctx->resumed_u64 = rr.obj_ref;
    return 0;
}

void test_lower_prim_native_loop_ovf_deopt_to_resume_boxed() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          resume_g(arena, 4u);
    slot_ssa_builder    ssa(resume_g, 4u, 8u);

    // Function: acc_loop(acc0: i64, step: i64, n: i64) -> i64
    //   i = 0
    //   while i < n:
    //     acc = checked_add_i64(acc, step)   [cutpoint 0]
    //     i = i + 1
    //   return acc
    ssa.begin_block(0u);
    ssa.set_loc(0u, 10);
    (void)ssa.bind_entry_param(0u, val_rep::i64);
    const auto p_step = ssa.bind_entry_param(1u, val_rep::i64);
    const auto p_n    = ssa.bind_entry_param(2u, val_rep::i64);
    const auto c0     = ssa.emit().constant<int64_t>(0);
    const auto c1     = ssa.emit().constant<int64_t>(1);
    ssa.write_local(0u, 3u, c0);
    ssa.emit_jump(1u);

    ssa.begin_block(1u);
    ssa.set_loc(8u, 11);
    const auto cur_acc = ssa.read_local(1u, 0u, val_rep::i64);
    const auto cur_i   = ssa.read_local(1u, 3u, val_rep::i64);
    const auto cmp     = ssa.emit().compare<int64_t>(cmp_pred::lt, {cur_i.id}, {p_n.id});
    ssa.emit_branch(cmp, 2u, 3u);

    ssa.begin_block(2u);
    ssa.seal_block(2u);
    ssa.set_loc(16u, 12);
    const auto next_acc = ssa.emit().binary<int64_t>(
        binary_kind::add, {cur_acc.id}, {p_step.id}, ovf_policy::deopt_on_ovf, 0u
    );
    ssa.write_local(2u, 0u, next_acc);
    const auto next_i
        = ssa.emit().binary<int64_t>(binary_kind::add, {cur_i.id}, c1, ovf_policy::wrap);
    ssa.write_local(2u, 3u, next_i);
    ssa.emit_jump(1u);

    ssa.seal_block(1u);

    ssa.begin_block(3u);
    ssa.seal_block(3u);
    ssa.set_loc(24u, 14);
    const val<any_rep> ret_arr[1] = {cur_acc};
    ssa.emit_return(ret_arr);
    assert(ssa.finalize());

    const slot_binding cp0_slots[4] = {
        {cur_acc.id, 0u, val_rep::i64},
        {p_step.id, 1u, val_rep::i64},
        {p_n.id, 2u, val_rep::i64},
        {cur_i.id, 3u, val_rep::i64},
    };
    cutpoint_desc cp0{};
    cp0.cutpoint_id     = 0u;
    cp0.resume_prim_pc  = next_acc.id;
    cp0.resume_ev_idx   = resume_g.blocks[2u].ev_begin;
    cp0.bc_offset       = 16u;
    cp0.slot_map_offset = encode_slot_map(resume_g, cp0_slots);
    cp0.slot_count      = 4u;
    assert(resume_g.cutpoints.push_back(cp0));

    prim_graph* opt_g = project_opt_graph(resume_g);
    assert(opt_g != nullptr);
    compile_metrics metrics{};
    assert(simplify_graph(*opt_g, &metrics));
    assert(sroa_containers(*opt_g, &metrics));
    assert(materialize_ownership(*opt_g, false, &metrics));

    ovf_deopt_ctx dctx{};
    dctx.resume_g = &resume_g;

    lower_env env{};
    env.on_deopt_spill_frame = on_loop_ovf_spill;
    env.deopt_ctx            = &dctx;
    env.deopt_sentinel_i64   = -777777LL;

    lower_config cfg{};
    cfg.abi      = entry_abi::c_scalar;
    cfg.resume_g = &resume_g;
    cfg.qualname = "prim_test_ovf_loop";
    cfg.filename = "test_prim.py";

    lower_result                    lres{};
    v16::substrate::InspectArtifact inspect{};
    auto*                           unit = compile_prim_unit(
        *opt_g, env, cfg, v16::substrate::host_arch(), &lres, &metrics, &inspect
    );
    assert(lres.ok() && unit != nullptr && unit->entry_ptrs[0] != nullptr);
    assert(metrics.hot_code_bytes > 0u && metrics.cold_code_bytes > 0u);
    assert(metrics.pc_loc_count > 0u && metrics.cutpoint_count == 1u);

    using loop_fn_t = int64_t (*)(int64_t, int64_t, int64_t);
    const auto fn   = reinterpret_cast<loop_fn_t>(unit->entry_ptrs[0]);

    // 1. In-range execution runs 100% natively in JIT loop with 0 deopts.
    assert(fn(100, 7, 10) == 170);
    assert(dctx.deopt_calls == 0u);

    // 2. Mid-loop hardware overflow on iteration i=1 (INT64_MAX - 3 + 7) spills live registers
    //    into step_cursor and seamlessly finishes iterations i=1,2,3 in resume_boxed!
    const int64_t near_max = INT64_MAX - 10;
    const int64_t sentinel = fn(near_max, 7, 4);
    assert(sentinel == -777777LL);
    assert(dctx.deopt_calls == 1u && dctx.last_cp == 0u && dctx.last_fault == V16_FAULT_NONE);
    const uint64_t expected_u64 = static_cast<uint64_t>(near_max) + 28ULL;
    assert(dctx.resumed_u64 == expected_u64);

    // 3. Verify sym_arena registration satisfies offline exporter bounds.
    v16::substrate::sym_record recs[16]{};
    const size_t               nrecs     = v16::substrate::copy_sym_records(recs, 16u);
    bool                       found_sym = false;
    for (size_t i = 0; i < nrecs; i += 1u) {
        if (recs[i].qualname != nullptr
            && std::strcmp(recs[i].qualname, "prim_test_ovf_loop") == 0) {
            found_sym         = true;
            const uint64_t sz = recs[i].end_pc - recs[i].start_pc;
            assert(sz > 0u);
            assert(recs[i].prologue_bytes <= recs[i].epilogue_offset);
            assert(recs[i].epilogue_offset <= sz);
            assert(recs[i].pc_loc_count > 0u);
        }
    }
    assert(found_sym);

    v16::substrate::release_unit_pin(unit);
}

struct mock_boxed_int {
    int64_t   refcnt    = 2;
    uint64_t  type_tag  = 1;
    uintptr_t lv_tag    = 1;
    uint32_t  digits[4] = {0, 0, 0, 0};
};

mock_boxed_int make_mock_int(int64_t v, int64_t rc = 2) noexcept {
    mock_boxed_int m{};
    m.refcnt = rc;
    if (v == 0) {
        m.lv_tag = 1u;
        return m;
    }
    const unsigned sign = (v < 0) ? 2u : 0u;
    const uint64_t uv   = (v < 0) ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
    uint64_t       rem  = uv;
    uintptr_t      cnt  = 0u;
    while (rem != 0ULL && cnt < 4u) {
        m.digits[cnt] = static_cast<uint32_t>(rem & ((1ULL << 30u) - 1ULL));
        rem >>= 30u;
        cnt += 1u;
    }
    m.lv_tag = (cnt << 3u) | sign;
    return m;
}

int64_t mock_unbox_3limb_slow(uint64_t raw_ptr, int32_t* ok_out) noexcept {
    const auto*     m   = reinterpret_cast<const mock_boxed_int*>(raw_ptr);
    const uintptr_t cnt = m->lv_tag >> 3u;
    if (cnt == 3u) {
        const uint64_t mag = static_cast<uint64_t>(m->digits[0])
                             | (static_cast<uint64_t>(m->digits[1]) << 30u)
                             | (static_cast<uint64_t>(m->digits[2]) << 60u);
        if (mag <= static_cast<uint64_t>(INT64_MAX)) {
            *ok_out        = 1;
            const bool neg = (m->lv_tag & 3u) == 2u;
            return neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
        }
    }
    *ok_out = 0;
    return 0;
}

uint32_t g_mock_dtor_calls      = 0;
uint32_t g_mock_pmost_inc_calls = 0;
uint32_t g_mock_pmost_dec_calls = 0;

void mock_cabi_decref(uint64_t raw_ptr) noexcept {
    auto* m = reinterpret_cast<mock_boxed_int*>(raw_ptr);
    m->refcnt -= 1;
    if (m->refcnt == 0) g_mock_dtor_calls += 1u;
}

void V16_PRESERVE_MOST mock_pmost_incref(uint64_t raw_ptr) noexcept {
    auto* m = reinterpret_cast<mock_boxed_int*>(raw_ptr);
    m->refcnt += 1;
    g_mock_pmost_inc_calls += 1u;
}

uint32_t V16_PRESERVE_MOST mock_pmost_decref(uint64_t raw_ptr) noexcept {
    auto* m = reinterpret_cast<mock_boxed_int*>(raw_ptr);
    g_mock_pmost_dec_calls += 1u;
    if (m->refcnt <= 1) return 1u;
    m->refcnt -= 1;
    return 0u;
}

void test_lower_prim_unbox_2limb_rc_pmost_and_status_out_tuple() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 2u);
    slot_ssa_builder    ssa(g, 2u, 4u);

    // Function: pair_unbox_rc(a_obj: obj_ref, b_obj: obj_ref) -> (a + b: i64, a - b: i64)
    // Also exercises retain_ref + release_ref on a_obj and b_obj.
    ssa.begin_block(0u);
    ssa.set_loc(0u, 20);
    const auto pa = ssa.bind_entry_param(0u, val_rep::obj_ref);
    const auto pb = ssa.bind_entry_param(1u, val_rep::obj_ref);
    const auto ra = ssa.emit().retain_ref({pa.id});
    const auto ua = ssa.emit().unbox<int64_t>(ra, 0u);
    const auto ub = ssa.emit().unbox<int64_t>({pb.id}, 0u);
    ssa.emit().release_ref(ra);
    ssa.emit().release_ref({pb.id});
    const auto sum  = ssa.emit().binary<int64_t>(binary_kind::add, ua, ub, ovf_policy::wrap);
    const auto diff = ssa.emit().binary<int64_t>(binary_kind::sub, ua, ub, ovf_policy::wrap);
    const val<any_rep> rets[2] = {sum, diff};
    ssa.emit_return(rets);
    assert(ssa.finalize());

    cutpoint_desc cp0{};
    assert(g.cutpoints.push_back(cp0));

    uint8_t   detached_flag = 0u;
    lower_env env{};
    env.int_layout.lv_tag_offset    = static_cast<int16_t>(offsetof(mock_boxed_int, lv_tag));
    env.int_layout.ob_digit0_offset = static_cast<int16_t>(offsetof(mock_boxed_int, digits));
    env.int_layout.non_size_bits    = 3u;
    env.int_layout.sign_mask        = 3u;
    env.int_layout.digit_shift      = 30u;
    env.int_layout.enabled          = 1u;
    env.unbox_int_fn                = mock_unbox_3limb_slow;
    env.detached_flag_addr          = &detached_flag;

    // Mode A: Free-threaded preserve_most RC contract + prim_status_out 2-tuple return.
    env.rc.is_free_threaded = 1u;
    env.rc.incref_pmost     = mock_pmost_incref;
    env.rc.decref_pmost     = mock_pmost_decref;
    env.rc.decref_cabi      = mock_cabi_decref;

    lower_config cfg{};
    cfg.abi          = entry_abi::prim_status_out;
    cfg.run_verifier = false;
    cfg.qualname     = "prim_test_unbox_tuple";

    lower_result lres{};
    auto*        unit = compile_prim_unit(g, env, cfg, v16::substrate::host_arch(), &lres);
    assert(lres.ok() && unit != nullptr);

    using status_fn_t = uint32_t (*)(uint64_t, uint64_t, prim_call_out*);
    const auto fn     = reinterpret_cast<status_fn_t>(unit->entry_ptrs[0]);

    g_mock_dtor_calls      = 0u;
    g_mock_pmost_inc_calls = 0u;
    g_mock_pmost_dec_calls = 0u;

    // Sweep 0, 1-limb, 2-limb (+/- 2^45), and 3-limb (2^61) values + final release_ref slow path!
    const int64_t cases[][2] = {
        {0, -1},
        {(1LL << 30) - 1, -(1LL << 30)},
        {1LL << 45, -(1LL << 45) + 12345},
        {1LL << 61, 99},
    };
    for (const auto& pair : cases) {
        mock_boxed_int ma = make_mock_int(pair[0], 2);
        mock_boxed_int mb = make_mock_int(pair[1], 1);
        prim_call_out  out{};
        const uint32_t st
            = fn(reinterpret_cast<uint64_t>(&ma), reinterpret_cast<uint64_t>(&mb), &out);
        assert(st == V16_STATUS_OK && out.status == V16_STATUS_OK);
        assert(out.rets[0].i64 == pair[0] + pair[1]);
        assert(out.rets[1].i64 == pair[0] - pair[1]);
        assert(ma.refcnt == 2);
        assert(mb.refcnt == 0);
    }
    assert(g_mock_dtor_calls == 4u);
    if (v16::substrate::host_supports_pmost()) {
        assert(g_mock_pmost_inc_calls == 4u);
        assert(g_mock_pmost_dec_calls == 8u);
    }

    // Detached unit flag triggers fast entry bailout with V16_STATUS_DETACHED.
    detached_flag     = 1u;
    mock_boxed_int m0 = make_mock_int(42, 2);
    mock_boxed_int m1 = make_mock_int(10, 2);
    prim_call_out  det_out{};
    const uint32_t dst
        = fn(reinterpret_cast<uint64_t>(&m0), reinterpret_cast<uint64_t>(&m1), &det_out);
    assert(dst == V16_STATUS_DETACHED && det_out.status == V16_STATUS_DETACHED);
    assert(m0.refcnt == 2 && m1.refcnt == 2);

    v16::substrate::release_unit_pin(unit);
}

uint32_t mock_failing_direct_call(
    uint32_t target_id, const uint64_t* args, uint32_t argc, prim_call_out* out, void*
) noexcept {
    assert(target_id == 77u && argc == 1u);
    if (args[0] < 1ULL) {
        out->status = V16_STATUS_EXC;
        return V16_STATUS_EXC;
    }
    out->status      = V16_STATUS_OK;
    out->rets[0].i64 = static_cast<int64_t>(args[0] * 3ULL);
    return V16_STATUS_OK;
}

void test_lower_prim_callee_exc_and_cross_isa_x86_64() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          g(arena, 2u);
    slot_ssa_builder    ssa(g, 2u, 4u);

    ssa.begin_block(0u);
    ssa.set_loc(4u, 30);
    const auto         p_owner  = ssa.bind_entry_param(0u, val_rep::obj_ref);
    const auto         p_val    = ssa.bind_entry_param(1u, val_rep::u64);
    const auto         sp       = ssa.emit().span_acquire({p_owner.id}, 0u, 8u, 0u);
    const val<any_rep> cargs[1] = {p_val};
    const auto         res      = ssa.emit().call_direct<int64_t>(77u, cargs, 0u);
    ssa.emit().span_release(sp);
    const val<any_rep> rets[1] = {res};
    ssa.emit_return(rets);

    // Unwind handler block 1 returns fallback constant 555 on callee exception.
    ssa.begin_block(1u);
    ssa.seal_block(1u);
    ssa.set_loc(20u, 33);
    const auto         c_handler = ssa.emit().constant<int64_t>(555);
    const val<any_rep> hrets[1]  = {c_handler};
    ssa.emit_return(hrets);
    assert(ssa.finalize());

    cutpoint_desc cp0{};
    cp0.cutpoint_id      = 0u;
    cp0.resume_prim_pc   = res.id;
    cp0.bc_offset        = 4u;
    cp0.active_span_mask = 1u;
    assert(g.cutpoints.push_back(cp0));

    exc_range er{};
    er.start_bc_offset = 0u;
    er.end_bc_offset   = 16u;
    er.handler_bb_id   = 1u;
    assert(g.exc_ranges.push_back(er));

    lower_env env{};
    env.direct_call_fn = mock_failing_direct_call;

    lower_config cfg{};
    cfg.abi          = entry_abi::prim_status_out;
    cfg.run_verifier = false;
    cfg.qualname     = "prim_test_callee_exc";

    // Fail closed when span_acquire/span_release hooks are absent.
    lower_result missing_span{};
    assert(
        compile_prim_unit(g, env, cfg, v16::substrate::TargetArch::X86_64, &missing_span) == nullptr
    );
    assert(!missing_span.ok() && std::string_view(missing_span.error) == "MISSING_SPAN_HOOK");

    env.span_slot_bytes      = 8u;
    env.span_acquire_slot_fn = +[](void*, uint64_t, uint32_t, uint32_t, void*) -> int32_t {
        return 0;
    };
    env.span_release_slot_fn = +[](void*, void*) {};

    // Cross-ISA X86_64 verification on ARM64 host.
    lower_result                    x64_res{};
    compile_metrics                 x64_metrics{};
    v16::substrate::InspectArtifact x64_insp{};
    auto*                           x64_unit = compile_prim_unit(
        g, env, cfg, v16::substrate::TargetArch::X86_64, &x64_res, &x64_metrics, &x64_insp
    );
    assert(x64_res.ok());
    assert(x64_metrics.hot_code_bytes > 0u && x64_metrics.cold_code_bytes > 0u);
    assert(!x64_insp.disasm.empty());
    if (v16::substrate::host_arch() != v16::substrate::TargetArch::X86_64) {
        assert(x64_unit == nullptr);
    } else if (x64_unit != nullptr) {
        v16::substrate::release_unit_pin(x64_unit);
    }

    // Native host execution: success path vs V16_FAULT_CALLEE_EXC unwind into resume_boxed.
    lower_result hres{};
    auto*        unit = compile_prim_unit(g, env, cfg, v16::substrate::host_arch(), &hres);
    assert(hres.ok() && unit != nullptr);

    using fn_t    = uint32_t (*)(uint64_t, uint64_t, prim_call_out*);
    const auto fn = reinterpret_cast<fn_t>(unit->entry_ptrs[0]);

    prim_call_out ok_out{};
    assert(fn(0x1234ULL, 14ULL, &ok_out) == V16_STATUS_OK);
    assert(ok_out.rets[0].i64 == 42);

    prim_call_out exc_out{};
    assert(fn(0x1234ULL, 0ULL, &exc_out) == V16_STATUS_EXC);
    assert(exc_out.status == V16_STATUS_EXC);
    assert(exc_out.cutpoint_id == 0u);
    assert(exc_out.fault_kind == V16_FAULT_CALLEE_EXC);

    step_cursor cur{};
    cur.fault_kind = exc_out.fault_kind;
    mock_host_state st{};
    resume_host     host{};
    host.ctx               = &st;
    host.on_release_span   = mock_release_span;
    host.on_host_prim      = mock_host_prim;
    host.on_return         = ovf_return_cb;
    const resume_result rr = resume_boxed(g, cur, g.cutpoints[exc_out.cutpoint_id], host, nullptr);
    assert(rr.status == resume_status::returned && rr.obj_ref == 555ULL);
    assert(st.callee_runs == 0u && st.span_rel_cnt[0] == 1u);

    v16::substrate::release_unit_pin(unit);
}

struct mock_epoch_box {
    uint64_t epoch   = 0;
    int64_t  payload = 0;
};

void test_fix2_ownership_and_ssa_builder_regressions() {
    // 1. Mutually-exclusive region_branch arms owning the same box(7) must emit 0 retain_ref.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        graph_builder       b(g);
        assert(g.ensure_block(2u));
        prim_node p0{};
        p0.op                  = static_cast<uint8_t>(prim_op::constant);
        p0.rep                 = val_rep::bool_;
        p0.subop               = static_cast<uint8_t>(const_kind::block_param);
        const uint32_t flag_id = g.add_node(p0, {0u, 1});
        assert(g.blocks[0u].params.push(arena, flag_id));

        prim_node p2{};
        p2.op                = static_cast<uint8_t>(prim_op::constant);
        p2.rep               = val_rep::obj_ref;
        p2.subop             = static_cast<uint8_t>(const_kind::block_param);
        p2.aux_id            = 2u;
        const uint32_t jp_id = g.add_node(p2, {0u, 1});
        assert(g.blocks[2u].params.push(arena, jp_id));

        b.set_block(0u);
        const auto         c7    = b.constant<int64_t>(7);
        const auto         bx    = b.box<int64_t>(c7);
        const val<any_rep> a2[1] = {bx};
        b.region_branch({flag_id}, 1u, 2u, {}, a2);

        b.set_block(1u);
        const val<any_rep> r1[1] = {bx};
        b.emit_return(r1);

        b.set_block(2u);
        const val<any_rep> r2[1] = {val<obj_ref>{jp_id}};
        b.emit_return(r2);

        compile_metrics m{};
        assert(materialize_ownership(g, true, &m));
        assert(m.rc_ops_survived == 0u);
        assert(verify_graph(g, nullptr, true).ok());
    }

    // 2. Branch arm trampoline isolation (retain_ref + Edge-Kill release_ref) & Theorem 2 guard.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);
        ssa.begin_block(0u);
        const auto flag = ssa.bind_entry_param(0u, val_rep::bool_);
        const auto arg  = ssa.bind_entry_param(1u, val_rep::obj_ref);
        g.nodes[arg.id].policy |= MEM_PROVEN_ATOMIC_LEAF;
        const auto c7 = ssa.emit().constant<int64_t>(7);
        const auto bx = ssa.emit().box<int64_t>(c7);
        ssa.emit_branch({flag.id}, 1u, 2u);

        ssa.begin_block(1u);
        ssa.seal_block(1u);
        ssa.push_eval(1u, bx);
        ssa.emit_jump(3u);

        ssa.begin_block(2u);
        ssa.seal_block(2u);
        ssa.push_eval(2u, arg);
        ssa.emit_jump(3u);

        ssa.begin_block(3u);
        ssa.seal_block(3u);
        const auto         res    = ssa.pop_eval(3u);
        const val<any_rep> ret[1] = {res};
        ssa.emit_return(ret);
        assert(ssa.finalize());

        compile_metrics m{};
        assert(materialize_ownership(g, true, &m));
        assert(m.rc_ops_survived == 1u);
        assert(verify_graph(g, nullptr, true).ok());
        // Entry block bb0 must have 0 retain_ref and 0 release_ref before region_branch!
        for (uint32_t id : g.blocks[0u].insts.span()) {
            const auto op = static_cast<prim_op>(g.nodes[id].op);
            assert(op != prim_op::retain_ref && op != prim_op::release_ref);
        }
        // False path must release dead bx; true path must have 0 release_ref!
        uint32_t rel_cnt = 0u;
        for (const auto& bb : g.blocks) {
            for (uint32_t id : bb.insts.span()) {
                if (static_cast<prim_op>(g.nodes[id].op) == prim_op::release_ref) rel_cnt += 1u;
            }
        }
        assert(rel_cnt == 1u);
    }
    // Theorem 2 negative control: dead non-leaf call_direct result after side effect -> rejected!
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const auto obj = ssa.bind_entry_param(0u, val_rep::obj_ref);
        const auto v1  = ssa.emit().constant<int64_t>(1);
        ssa.emit().store_field<int64_t>({obj.id}, 0u, v1);
        (void)ssa.emit().call_direct<obj_ref>(5u, {}, 0u);   // Non-leaf owned result goes unused!
        ssa.emit_return();
        assert(ssa.finalize());
        assert(materialize_ownership(g, false, nullptr));
        assert(verify_graph(g).err == verify_err::post_effect_may_run_py);
    }

    // 3. Two read_local borrow_pin projections of the same owned box share owner_root.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const auto c42 = ssa.emit().constant<int64_t>(42);
        const auto bx  = ssa.emit().box<int64_t>(c42);
        ssa.write_local(0u, 0u, bx);
        const auto p1 = ssa.read_local(0u, 0u, val_rep::obj_ref);
        const auto p2 = ssa.read_local(0u, 0u, val_rep::obj_ref);
        assert(p1.id != p2.id);
        const val<any_rep> rets[2] = {p1, p2};
        ssa.emit_return(rets);
        assert(ssa.finalize());
        assert(verify_graph(g).err == verify_err::missing_owner_or_anchor);
        compile_metrics m{};
        assert(materialize_ownership(g, false, &m));
        assert(m.rc_ops_survived == 1u);
        assert(verify_graph(g).ok());
    }

    // 4. const_kind::unbound must not collapse with literal 0 on `if flag: x = 0`.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);
        ssa.begin_block(0u);
        const auto flag = ssa.bind_entry_param(0u, val_rep::bool_);
        ssa.emit_branch({flag.id}, 1u, 2u);

        ssa.begin_block(1u);
        ssa.seal_block(1u);
        const auto z0 = ssa.emit().constant<int64_t>(0);
        ssa.write_local(1u, 1u, z0);
        ssa.emit_jump(3u);

        ssa.begin_block(2u);
        ssa.seal_block(2u);
        ssa.emit_jump(3u);

        ssa.begin_block(3u);
        ssa.seal_block(3u);
        const auto         rd     = ssa.read_local(3u, 1u, val_rep::i64);
        const auto         c1     = ssa.emit().constant<int64_t>(1);
        const auto         plus   = ssa.emit().binary<int64_t>(binary_kind::add, {rd.id}, c1);
        const val<any_rep> ret[1] = {plus};
        ssa.emit_return(ret);
        assert(ssa.finalize());

        assert(g.blocks[3u].params.size == 1u);
        const uint32_t arm1_val = g.edge_args(1u, 0u)[0];
        const uint32_t arm2_val = g.edge_args(2u, 0u)[0];
        assert(static_cast<const_kind>(g.nodes[arm1_val].subop) == const_kind::literal);
        assert(static_cast<const_kind>(g.nodes[arm2_val].subop) == const_kind::unbound);
        assert(simplify_graph(g, nullptr));
        const uint32_t ret_val = g.edge_args(3u, 0u)[0];
        assert(static_cast<prim_op>(g.nodes[ret_val].op) == prim_op::binary);
    }

    // 5. coerce_edge_val on region_branch splits critical edge instead of boxing in pred_bb.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 3u);
        slot_ssa_builder    ssa(g, 3u);
        ssa.begin_block(0u);
        const auto flag = ssa.bind_entry_param(0u, val_rep::bool_);
        const auto obj0 = ssa.bind_entry_param(1u, val_rep::obj_ref);
        g.nodes[obj0.id].policy |= MEM_PROVEN_ATOMIC_LEAF;
        const auto i99 = ssa.emit().constant<int64_t>(99);
        ssa.write_local(0u, 2u, i99);
        ssa.emit_branch({flag.id}, 1u, 2u);

        ssa.begin_block(1u);
        ssa.seal_block(1u);
        ssa.write_local(1u, 2u, obj0);
        ssa.emit_jump(2u);

        ssa.begin_block(2u);
        ssa.seal_block(2u);
        const auto         merged = ssa.read_local(2u, 2u, val_rep::obj_ref);
        const val<any_rep> ret[1] = {merged};
        ssa.emit_return(ret);
        assert(ssa.finalize());

        for (uint32_t id : g.blocks[0u].insts.span()) {
            assert(static_cast<prim_op>(g.nodes[id].op) != prim_op::box);
        }
        assert(g.blocks.size() == 4u);
        assert(materialize_ownership(g, true, nullptr));
        assert(verify_graph(g, nullptr, true).ok());
    }

    // 6. Eval stack depth mismatch across incoming edges or set_entry_eval_depth fails finalize().
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const auto flag = ssa.bind_entry_param(0u, val_rep::bool_);
        ssa.emit_branch({flag.id}, 1u, 2u);

        ssa.begin_block(1u);
        ssa.seal_block(1u);
        const auto c1 = ssa.emit().constant<int64_t>(1);
        ssa.push_eval(1u, c1);
        ssa.emit_jump(3u);

        ssa.begin_block(2u);
        ssa.seal_block(2u);
        ssa.push_eval(2u, c1);
        ssa.push_eval(2u, c1);
        ssa.emit_jump(3u);

        ssa.begin_block(3u);
        ssa.seal_block(3u);
        ssa.emit_return();
        assert(!ssa.finalize());
    }

    // 7. Typed SSA guard_epoch: LICM hoists invariant SSA RHS only, plus native lowering & deopt.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 3u);
        slot_ssa_builder    ssa(g, 3u);
        ssa.begin_block(0u);
        const auto p_obj = ssa.bind_entry_param(0u, val_rep::obj_ref);
        const auto p_ep  = ssa.bind_entry_param(1u, val_rep::u64);
        const auto c0    = ssa.emit().constant<uint64_t>(0u);
        const auto c1    = ssa.emit().constant<uint64_t>(1u);
        const auto c10   = ssa.emit().constant<uint64_t>(10u);
        ssa.write_local(0u, 2u, c0);
        ssa.emit_jump(1u);

        ssa.begin_block(1u);
        const auto cur_k = ssa.read_local(1u, 2u, val_rep::u64);
        ssa.emit().guard_epoch({p_obj.id}, 0u, val<uint64_t>{p_ep.id}, 0u);    // Loop-invariant!
        ssa.emit().guard_epoch({p_obj.id}, 0u, val<uint64_t>{cur_k.id}, 1u);   // Loop-varying!
        const auto nxt_k = ssa.emit().binary<uint64_t>(binary_kind::add, {cur_k.id}, c1);
        ssa.write_local(1u, 2u, nxt_k);
        const auto more = ssa.emit().compare<uint64_t>(cmp_pred::lt, nxt_k, c10);
        ssa.emit_branch(more, 1u, 2u);
        ssa.seal_block(1u);

        ssa.begin_block(2u);
        ssa.seal_block(2u);
        ssa.emit_return();
        assert(ssa.finalize());

        compile_metrics m{};
        assert(simplify_graph(g, &m));
        assert(m.guards_hoisted_licm == 1u);
    }
    // Native execution of SSA guard_epoch(base, 0, exp_epoch_val, 0).
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);
        ssa.begin_block(0u);
        const auto p_obj = ssa.bind_entry_param(0u, val_rep::obj_ref);
        const auto p_exp = ssa.bind_entry_param(1u, val_rep::u64);
        ssa.emit().guard_epoch({p_obj.id}, 0u, val<uint64_t>{p_exp.id}, 0u);
        const auto         pay    = ssa.emit().load_field<int64_t>({p_obj.id}, 1u);
        const val<any_rep> ret[1] = {pay};
        ssa.emit_return(ret);
        assert(ssa.finalize());

        cutpoint_desc cp0{};
        cp0.cutpoint_id = 0u;
        assert(g.cutpoints.push_back(cp0));
        assert(verify_graph(g).ok());

        const field_desc fds[2] = {
            {static_cast<int32_t>(offsetof(mock_epoch_box, epoch)), 8u, 0u, 0u, 0u},
            {static_cast<int32_t>(offsetof(mock_epoch_box, payload)), 8u, 0u, 0u, 0u},
        };
        lower_env env{};
        env.fields = fds;
        lower_config cfg{};
        cfg.abi      = entry_abi::prim_status_out;
        cfg.qualname = "prim_test_ssa_guard_epoch";

        lower_result x64_res{};
        auto* x64_u = compile_prim_unit(g, env, cfg, v16::substrate::TargetArch::X86_64, &x64_res);
        assert(x64_res.ok());
        if (x64_u != nullptr) v16::substrate::release_unit_pin(x64_u);

        lower_result hres{};
        auto*        unit = compile_prim_unit(g, env, cfg, v16::substrate::host_arch(), &hres);
        assert(hres.ok() && unit != nullptr);
        using fn_t    = uint32_t (*)(uint64_t, uint64_t, prim_call_out*);
        const auto fn = reinterpret_cast<fn_t>(unit->entry_ptrs[0]);

        mock_epoch_box box_inst{0x123456789ABCDEF0ULL, 4242};
        prim_call_out  ok_out{};
        assert(
            fn(reinterpret_cast<uint64_t>(&box_inst), 0x123456789ABCDEF0ULL, &ok_out)
            == V16_STATUS_OK
        );
        assert(ok_out.rets[0].i64 == 4242);

        prim_call_out bad_out{};
        assert(
            fn(reinterpret_cast<uint64_t>(&box_inst), 0x123456789ABCDEF1ULL, &bad_out)
            == V16_STATUS_EXC
        );
        assert(bad_out.cutpoint_id == 0u && bad_out.fault_kind == V16_FAULT_NONE);
        v16::substrate::release_unit_pin(unit);
    }

    // 8. Unreachable single-entry loop (`return; while cond: pass; return x`) terminates cleanly.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);
        ssa.begin_block(0u);
        const auto cond = ssa.bind_entry_param(1u, val_rep::bool_);
        ssa.emit_return();

        ssa.begin_block(1u);
        ssa.emit_branch({cond.id}, 1u, 2u);
        ssa.seal_block(1u);

        ssa.begin_block(2u);
        ssa.seal_block(2u);
        const auto dead_v = ssa.read_local(2u, 0u, val_rep::i64);
        assert(dead_v.id < g.nodes.size());
        assert(static_cast<prim_op>(g.nodes[dead_v.id].op) == prim_op::borrow_pin);
        const uint32_t dead_src = g.nodes[dead_v.id].lhs;
        assert(static_cast<prim_op>(g.nodes[dead_src].op) == prim_op::constant);
        assert(static_cast<const_kind>(g.nodes[dead_src].subop) == const_kind::unbound);
        const val<any_rep> ret[1] = {dead_v};
        ssa.emit_return(ret);
        assert(ssa.finalize());
    }

    // 9. Scalar unbound sentinel joined into obj_ref block param stays unbound(obj_ref), never box.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);

        ssa.begin_block(0u);
        const auto flag    = ssa.bind_entry_param(0u, val_rep::bool_);
        const auto pre_unb = ssa.read_local(0u, 1u, val_rep::i64);
        assert(
            static_cast<const_kind>(g.nodes[g.nodes[pre_unb.id].lhs].subop) == const_kind::unbound
        );
        ssa.emit_branch({flag.id}, 1u, 2u);

        ssa.begin_block(1u);
        ssa.seal_block(1u);
        const auto c42 = ssa.emit().constant<int64_t>(42);
        const auto b42 = ssa.emit().box<int64_t>(c42);
        ssa.write_local(1u, 1u, b42);
        ssa.emit_jump(2u);

        ssa.begin_block(2u);
        ssa.seal_block(2u);
        const auto         joined = ssa.read_local(2u, 1u, val_rep::obj_ref);
        const val<any_rep> ret[1] = {joined};
        ssa.emit_return(ret);
        assert(ssa.finalize());

        uint32_t box_cnt = 0u;
        for (const auto& blk : g.blocks) {
            for (uint32_t id : blk.insts.span()) {
                if (static_cast<prim_op>(g.nodes[id].op) == prim_op::box) box_cnt += 1u;
            }
        }
        assert(box_cnt == 1u);
        const cfg_edge false_edge = g.blocks[2u].in_edges.data[0];
        const uint32_t false_arg
            = g.blocks[false_edge.pred_bb].edge_args[false_edge.branch_arm].data[0];
        assert(g.nodes[false_arg].rep == val_rep::obj_ref);
        assert(static_cast<const_kind>(g.nodes[false_arg].subop) == const_kind::unbound);
    }

    // 10. Dead block param retains across stealing call; pre-released owned arg is rejected.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const auto         c7       = ssa.emit().constant<int64_t>(7);
        const auto         owned    = ssa.emit().box<int64_t>(c7);
        const val<any_rep> cargs[1] = {{owned.id}};
        const auto cid = ssa.emit().call_frame_pure<int64_t>(0u, pure_call_eff::pure_total, cargs);
        g.nodes[cid.id].policy |= CALL_STEALS_ARG_REFS;
        ssa.write_local(0u, 0u, owned);
        ssa.emit_jump(1u);

        ssa.begin_block(1u);
        const uint32_t dead_pid = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::obj_ref,
                static_cast<uint8_t>(const_kind::block_param),
                0u,
                1u,
                0u,
                0u,
                0u
            },
            {0u, V16_NO_LINE}
        );
        assert(g.blocks[1u].params.push(arena, dead_pid));
        assert(g.blocks[0u].edge_args[0].push(arena, owned.id));
        auto& jn     = g.nodes[g.blocks[0u].insts.data[g.blocks[0u].insts.size - 1u]];
        jn.extra_u16 = 1u;
        ssa.seal_block(1u);
        ssa.emit_return();
        assert(ssa.finalize());
        assert(materialize_ownership(g));
        assert(verify_graph(g).ok());
    }
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 0u);
        slot_ssa_builder    ssa(g, 0u);
        ssa.begin_block(0u);
        const auto c7    = ssa.emit().constant<int64_t>(7);
        const auto owned = ssa.emit().box<int64_t>(c7);
        ssa.emit().release_ref(owned);
        const val<any_rep> ret[1] = {{owned.id}};
        ssa.emit_return(ret);
        assert(ssa.finalize());
        assert(!materialize_ownership(g));
    }

    // 11. OOM-safe split_branch_edge leaves edge_args intact; verify_graph checks guard_epoch u64.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const auto cond = ssa.bind_entry_param(0u, val_rep::bool_);
        ssa.emit_branch({cond.id}, 1u, 2u);
        ssa.begin_block(1u);
        const uint32_t p1 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::block_param),
                0u,
                1u,
                0u,
                0u,
                0u
            },
            {0u, V16_NO_LINE}
        );
        assert(g.blocks[1u].params.push(arena, p1));
        const auto c1 = ssa.emit().constant<int64_t>(1);
        assert(g.blocks[0u].edge_args[0].push(arena, c1.id));
        ssa.seal_block(1u);
        ssa.emit_return();
        ssa.begin_block(2u);
        ssa.seal_block(2u);
        ssa.emit_return();
        assert(ssa.finalize());

        const auto* orig_ptr = g.blocks[0u].edge_args[0].data;
        arena.mark_oom();
        assert(g.split_branch_edge(0u, 0u, 1u) == UINT32_MAX);
        assert(g.blocks[0u].edge_args[0].data == orig_ptr);
        assert(g.blocks[0u].edge_args[0].size == 1u);
    }
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);
        ssa.begin_block(0u);
        const auto p_obj = ssa.bind_entry_param(0u, val_rep::obj_ref);
        const auto p_i32 = ssa.bind_entry_param(1u, val_rep::i32);
        ssa.emit().guard_epoch({p_obj.id}, 0u, 1u, 0u);
        ssa.emit_return();
        assert(ssa.finalize());
        cutpoint_desc cp0{};
        assert(g.cutpoints.push_back(cp0));
        for (uint32_t id : g.blocks[0u].insts.span()) {
            if (static_cast<prim_op>(g.nodes[id].op) == prim_op::guard_epoch) {
                g.nodes[id].subop = static_cast<uint8_t>(epoch_rhs_kind::ssa_u64);
                g.nodes[id].rhs   = p_i32.id;
            }
        }
        assert(verify_graph(g).err == verify_err::edge_arity_or_rep_mismatch);
    }
}

uint64_t                   dummy_cabi_helper_i64(uint64_t a, uint64_t b) noexcept { return a + b; }
uint64_t V16_PRESERVE_MOST dummy_pmost_helper_i64(uint64_t a, uint64_t b) noexcept { return a ^ b; }

void test_fix3_recovery_stepping_lifo_and_spill_validator() {
    static_assert(V16_ABI_VERSION == 1903u);
    static_assert(V16_STATUS_BOXED == 4u);
    static_assert(sizeof(compile_metrics) == 36u);

    // Suite A: Multi-trip native <-> resume_boxed with live span_guard disarm across at_block,
    // persistent virt_handles[64] (no double materialization + dynamic alloc_virt refresh),
    // ext_locals virt field base, observer handoff suppression, and outer exc_range fallback.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 24u);

        // bb0: two alloc_virt aliases (id=3) -> jump bb1
        // bb1: dynamic alloc_virt (id=5) + deopt_continue (bc=12, covered by inner & outer)
        // bb2 (inner handler): return 111
        // bb3 (outer handler): return v0 == v1 && v5 != 0 ? 777 : 0
        const uint32_t bb0 = 0u, bb1 = 1u, bb2 = 2u, bb3 = 3u;
        assert(g.ensure_block(bb3));

        const uint32_t av0 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::alloc_virt), val_rep::obj_ref, 0u, 0u, 0u, 0u, 0u, 3u
            },
            {4u, 10}
        );
        const uint32_t av1 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::alloc_virt), val_rep::obj_ref, 0u, 0u, 0u, 0u, 0u, 3u
            },
            {6u, 10}
        );
        const uint32_t j01 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_jump),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(bb1),
                0u,
                0u,
                0u
            },
            {8u, 11}
        );
        assert(g.blocks[bb0].insts.push(arena, av0));
        assert(g.blocks[bb0].insts.push(arena, av1));
        assert(g.blocks[bb0].insts.push(arena, j01));

        const uint32_t av5 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::alloc_virt), val_rep::obj_ref, 0u, 0u, 0u, 0u, 0u, 5u
            },
            {10u, 12}
        );
        const uint32_t dc1 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::deopt_continue),
                val_rep::void_,
                static_cast<uint8_t>(V16_FAULT_CALLEE_EXC),
                0u,
                0u,
                0u,
                0u,
                0u
            },
            {12u, 13}
        );
        assert(g.blocks[bb1].insts.push(arena, av5));
        assert(g.blocks[bb1].insts.push(arena, dc1));

        val_slot c111{};
        c111.u64            = 111ULL;
        const uint32_t n111 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::u64,
                static_cast<uint8_t>(const_kind::literal),
                0u,
                0u,
                0u,
                g.intern_const(c111, val_rep::u64),
                0u
            },
            {20u, 20}
        );
        const uint32_t r2 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_jump),
                val_rep::void_,
                0u,
                0u,
                PRIM_RETURN_BB,
                0u,
                0u,
                0u
            },
            {22u, 20}
        );
        assert(g.blocks[bb2].insts.push(arena, n111));
        assert(g.blocks[bb2].insts.push(arena, r2));
        assert(g.blocks[bb2].edge_args[0].push(arena, n111));

        const uint32_t r3 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_jump),
                val_rep::void_,
                0u,
                0u,
                PRIM_RETURN_BB,
                0u,
                0u,
                0u
            },
            {30u, 30}
        );
        assert(g.blocks[bb3].insts.push(arena, r3));
        assert(g.blocks[bb3].edge_args[0].push(arena, av0));
        assert(g.blocks[bb3].edge_args[0].push(arena, av1));
        assert(g.blocks[bb3].edge_args[0].push(arena, av5));

        // Disjoint CPython 3.11+ try/except/finally table: er_out covers bb2's handler range
        // [20, 28) rather than bb1's try body [10, 16), proving failed handler entry (-1) chains
        // to the enclosing finally handler bb3 via bb2's head bc_offset!
        exc_range er_in{};
        er_in.start_bc_offset = 10u;
        er_in.end_bc_offset   = 16u;
        er_in.handler_bb_id   = bb2;
        exc_range er_out{};
        er_out.start_bc_offset = 20u;
        er_out.end_bc_offset   = 28u;
        er_out.handler_bb_id   = bb3;
        assert(g.exc_ranges.push_back(er_in));
        assert(g.exc_ranges.push_back(er_out));

        struct HostCtx {
            uint32_t mat_calls     = 0u;
            uint32_t span_rel_mask = 0u;
            int      bb1_verdict   = 1;
            int      bb2_verdict   = -1;
            int      bb3_verdict   = 0;
            uint64_t seen_ext0     = 0ULL;
            uint64_t seen_ext1     = 0ULL;
        } hctx{};

        uint64_t vhandles[64]{};
        val_slot ext_slots[8]{};
        uint8_t  ext_assigned[8]{};
        ext_slots[4].u64 = 0x1111ULL;
        ext_slots[5].u64 = 0x2222ULL;
        ext_assigned[4]  = 1u;
        ext_assigned[5]  = 1u;

        step_cursor cur{};
        cur.ext_locals       = ext_slots;
        cur.ext_assigned     = ext_assigned;
        cur.ext_locals_count = 8u;

        virt_obj_plan vplan{};
        vplan.virt_obj_id = 3u;
        vplan.field_start = V16_HOT_SLOTS + 4u;   // slot 20 -> ext_locals[4..5]
        vplan.field_count = 2u;

        cutpoint_desc cp0{};
        cp0.resume_prim_pc   = j01;
        cp0.bc_offset        = 8u;
        cp0.active_span_mask = 0x3u;
        cp0.virt_obj_count   = 1u;
        cp0.virt_plans       = &vplan;

        resume_host host{};
        host.ctx          = &hctx;
        host.virt_handles = vhandles;
        host.on_materialize_virt
            = [](
                  void* raw, const virt_obj_plan& pl, const val_slot* fields, uint64_t* out_h
              ) noexcept -> int {
            auto* c = static_cast<HostCtx*>(raw);
            c->mat_calls += 1u;
            if (fields == nullptr || pl.virt_obj_id != 3u) return -1;
            c->seen_ext0 = fields[0].u64;
            c->seen_ext1 = fields[1].u64;
            *out_h       = 0xABC00003ULL;
            return 0;
        };
        host.on_release_span = [](void* raw, uint8_t s, step_cursor*) noexcept {
            static_cast<HostCtx*>(raw)->span_rel_mask |= (1u << s);
        };
        host.on_host_prim = [](void*,
                               uint32_t         nid,
                               const prim_node& n,
                               std::span<const uint32_t>,
                               val_slot* sv,
                               step_cursor*) noexcept -> int {
            if (static_cast<prim_op>(n.op) == prim_op::alloc_virt && n.rhs == 5u) {
                sv[nid].obj_ref = 0xDEF00005ULL;
                return 0;
            }
            return -1;
        };
        host.on_try_enter_block
            = [](void* raw, uint32_t bb_id, const val_slot*, step_cursor*) noexcept -> int {
            const auto* c = static_cast<const HostCtx*>(raw);
            if (bb_id == 1u) return c->bb1_verdict;
            if (bb_id == 2u) return c->bb2_verdict;
            if (bb_id == 3u) return c->bb3_verdict;
            return 0;
        };
        host.on_return
            = [](
                  void*, std::span<const val_slot> rv, std::span<const val_rep>, uint64_t* out
              ) noexcept -> int {
            if (rv.size() == 3u && rv[0].obj_ref == 0xABC00003ULL && rv[1].obj_ref == 0xABC00003ULL
                && rv[2].obj_ref == 0xDEF00005ULL) {
                *out = 777ULL;
                return 0;
            }
            *out = rv.empty() ? 0ULL : rv[0].u64;
            return 0;
        };

        // Observer active -> on_try_enter_block MUST be suppressed (`can_handoff == false`).
        step_observer obs{};
        obs.granularity = V16_STEP_LINE_CHANGE;
        obs.on_step     = [](void*, uint32_t, uint8_t, prim_loc, const step_cursor*) noexcept {
            return V16_STEP_CONTINUE;
        };
        {
            step_cursor obs_cur = cur;
            uint64_t    obs_vh[64]{};
            resume_host obs_host = host;
            HostCtx     obs_hctx{};
            obs_hctx.bb1_verdict  = 1;
            obs_host.ctx          = &obs_hctx;
            obs_host.virt_handles = obs_vh;
            const auto obs_res    = resume_boxed(g, obs_cur, cp0, obs_host, &obs);
            assert(obs_res.status == resume_status::returned && obs_res.obj_ref == 111ULL);
            assert(obs_hctx.span_rel_mask == 0x3u);
        }

        // Trip 1 (no observer): handoff at bb1 -> span_guard disarmed, virt_obj 3 materialized.
        const auto r_trip1 = resume_boxed(g, cur, cp0, host, nullptr);
        assert(r_trip1.status == resume_status::at_block && r_trip1.bb_id == bb1);
        assert(hctx.mat_calls == 1u);
        assert(hctx.seen_ext0 == 0x1111ULL && hctx.seen_ext1 == 0x2222ULL);
        assert(hctx.span_rel_mask == 0u);
        assert(cur.active_span_mask == 0x3u);
        assert(cur.virt_materialized_mask == (1ULL << 3u));
        assert(vhandles[3] == 0xABC00003ULL);

        // Negative control A1: re-entering with virt_materialized_mask != 0 and null virt_handles
        // fails closed and releases active spans.
        cutpoint_desc cp1  = cp0;
        cp1.resume_prim_pc = av5;
        cp1.bc_offset      = 10u;
        {
            step_cursor bad_cur = cur;
            HostCtx     bad_hctx{};
            resume_host bad_host  = host;
            bad_host.ctx          = &bad_hctx;
            bad_host.virt_handles = nullptr;
            const auto bad_res    = resume_boxed(g, bad_cur, cp1, bad_host, nullptr);
            assert(bad_res.status == resume_status::raised);
            assert(bad_hctx.span_rel_mask == 0x3u);
            assert(bad_cur.active_span_mask == 0u);
        }

        // Negative control A2: boundary-straddling virt_obj_plan field span fails closed before
        // invoking on_materialize_virt with a null fields pointer.
        {
            virt_obj_plan bad_plan         = vplan;
            bad_plan.field_start           = V16_HOT_SLOTS - 1u;
            bad_plan.field_count           = 2u;
            cutpoint_desc bad_cp           = cp0;
            bad_cp.virt_plans              = &bad_plan;
            step_cursor bad_cur            = cur;
            bad_cur.virt_materialized_mask = 0ULL;
            uint64_t    bad_vh[64]{};
            HostCtx     bad_hctx{};
            resume_host bad_host  = host;
            bad_host.ctx          = &bad_hctx;
            bad_host.virt_handles = bad_vh;
            const auto bad_res    = resume_boxed(g, bad_cur, bad_cp, bad_host, nullptr);
            assert(bad_res.status == resume_status::raised);
            assert(bad_hctx.mat_calls == 0u);
            assert(bad_hctx.span_rel_mask == 0x3u);
        }

        // Negative control A3 (ephemeral_vm): when virt_handles == nullptr and dynamic alloc_virt
        // runs inside resume_boxed, try_handoff refuses native handoff at bb2 (stays boxed -> 111)
        // and span_guard clears virt_materialized_mask on terminal exit.
        {
            cutpoint_desc eph_cp{};
            eph_cp.resume_prim_pc   = av5;
            eph_cp.bc_offset        = 10u;
            eph_cp.active_span_mask = 0x1u;
            step_cursor eph_cur{};
            HostCtx     eph_hctx{};
            eph_hctx.bb1_verdict = 0;
            eph_hctx.bb2_verdict = 1;   // Requests at_block, MUST be blocked by dynamic alloc_virt!
            resume_host eph_host = host;
            eph_host.ctx         = &eph_hctx;
            eph_host.virt_handles = nullptr;
            const auto eph_res    = resume_boxed(g, eph_cur, eph_cp, eph_host, nullptr);
            assert(eph_res.status == resume_status::returned && eph_res.obj_ref == 111ULL);
            assert(eph_cur.virt_materialized_mask == 0ULL);
            assert(eph_hctx.span_rel_mask == 0x1u);
        }

        // Trip 2: re-enter at bb1 head with entry_is_post_call=true, bb1 stays boxed (0),
        // dynamic alloc_virt(5) populates vhandles[5], deopt_continue unwinds: bb2 refuses (-1) ->
        // chains via disjoint range [20, 28) to outer handler bb3 (0), and releases spans!
        hctx.bb1_verdict        = 0;
        hctx.bb2_verdict        = -1;
        hctx.bb3_verdict        = 0;
        host.entry_is_post_call = true;
        const auto r_trip2      = resume_boxed(g, cur, cp1, host, nullptr);
        assert(r_trip2.status == resume_status::returned && r_trip2.obj_ref == 777ULL);
        assert(hctx.mat_calls == 1u);
        assert(vhandles[5] == 0xDEF00005ULL);
        assert((cur.virt_materialized_mask & (1ULL << 5u)) != 0ULL);
        assert(hctx.span_rel_mask == 0x3u);
        assert(cur.active_span_mask == 0u);
    }

    // Suite B: >32 block params (40 params) x 50,000 backedge trips with 0 resume_g.arena growth.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 0u);
        const uint32_t      bb_loop = 1u;
        assert(g.ensure_block(bb_loop));

        val_slot c0{}, c1{}, clim{};
        c0.i64            = 0;
        c1.i64            = 1;
        clim.i64          = 50000;
        const uint32_t n0 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::literal),
                0u,
                0u,
                0u,
                g.intern_const(c0, val_rep::i64),
                0u
            },
            {0u, 1}
        );
        const uint32_t n1 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::literal),
                0u,
                0u,
                0u,
                g.intern_const(c1, val_rep::i64),
                0u
            },
            {0u, 1}
        );
        const uint32_t nlim = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::literal),
                0u,
                0u,
                0u,
                g.intern_const(clim, val_rep::i64),
                0u
            },
            {0u, 1}
        );
        assert(g.blocks[0].insts.push(arena, n0));
        assert(g.blocks[0].insts.push(arena, n1));
        assert(g.blocks[0].insts.push(arena, nlim));

        uint32_t params[40]{};
        for (uint16_t k = 0; k < 40u; ++k) {
            val_slot ck{};
            ck.i64            = static_cast<int64_t>(k);
            const uint32_t nk = g.add_node(
                prim_node{
                    static_cast<uint8_t>(prim_op::constant),
                    val_rep::i64,
                    static_cast<uint8_t>(const_kind::literal),
                    0u,
                    0u,
                    0u,
                    g.intern_const(ck, val_rep::i64),
                    0u
                },
                {0u, 1}
            );
            assert(g.blocks[0].insts.push(arena, nk));
            assert(g.blocks[0].edge_args[0].push(arena, nk));
            params[k] = g.add_node(
                prim_node{
                    static_cast<uint8_t>(prim_op::constant),
                    val_rep::i64,
                    static_cast<uint8_t>(const_kind::block_param),
                    0u,
                    static_cast<uint16_t>(bb_loop),
                    k,
                    0u,
                    0u
                },
                {2u, V16_NO_LINE}
            );
            assert(g.blocks[bb_loop].params.push(arena, params[k]));
        }
        const uint32_t j_entry = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_jump),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(bb_loop),
                0u,
                0u,
                0u
            },
            {0u, 1}
        );
        assert(g.blocks[0].insts.push(arena, j_entry));

        // params[0] is trip counter; params[1..39] rotate each iteration!
        const uint32_t next_cnt = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::binary),
                val_rep::i64,
                static_cast<uint8_t>(binary_kind::add),
                static_cast<uint8_t>(ovf_policy::wrap),
                0u,
                0u,
                params[0],
                n1
            },
            {4u, 2}
        );
        const uint32_t keep_going = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::compare),
                val_rep::bool_,
                static_cast<uint8_t>(cmp_pred::lt),
                static_cast<uint8_t>(val_rep::i64),
                0u,
                0u,
                next_cnt,
                nlim
            },
            {6u, 2}
        );
        const uint32_t br = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_branch),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(bb_loop),
                static_cast<uint16_t>(PRIM_RETURN_BB),
                keep_going,
                0u
            },
            {8u, 2}
        );
        assert(g.blocks[bb_loop].insts.push(arena, next_cnt));
        assert(g.blocks[bb_loop].insts.push(arena, keep_going));
        assert(g.blocks[bb_loop].insts.push(arena, br));

        assert(g.blocks[bb_loop].edge_args[0].push(arena, next_cnt));
        for (uint16_t k = 1; k < 39u; ++k)
            assert(g.blocks[bb_loop].edge_args[0].push(arena, params[k + 1u]));
        assert(g.blocks[bb_loop].edge_args[0].push(arena, params[1]));
        assert(g.blocks[bb_loop].edge_args[1].push(arena, params[1]));

        cutpoint_desc cp{};
        cp.resume_prim_pc = n0;
        step_cursor  cur{};
        resume_host  host{};
        const size_t arena_before = arena.bytes_used();
        const auto   res          = resume_boxed(g, cur, cp, host, nullptr);
        assert(arena.bytes_used() == arena_before);
        assert(res.status == resume_status::returned);
        // 39-element ring [1..39] rotated left 49,999 times: 49999 % 39 = 1 -> slot 1 holds 2.
        assert(res.obj_ref == 2ULL);
    }

    // Suite C: #75 executed-edge line events invariant under block-ID renumbering, trampolines,
    // and acyclic equal-bc_offset forward block splits.
    auto run_stepping_graph = [](bool invert_block_ids) -> uint32_t {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 0u);
        // Under invert_block_ids=true, latch < loop_hdr (backedge target_bb > cur_bb) and
        // split_b < pre_a (acyclic forward equal-bc_offset edge target_bb < cur_bb).
        const uint32_t b1 = 1u, b2 = 2u, b3 = 3u, b4 = 4u;
        assert(g.ensure_block(b4));
        const uint32_t pre_a   = invert_block_ids ? b2 : b1;
        const uint32_t split_b = invert_block_ids ? b1 : b2;
        const uint32_t hdr_c   = invert_block_ids ? b4 : b3;
        const uint32_t tramp_d = b3 == hdr_c ? b4 : b3;

        val_slot c0{}, c1{}, c3{};
        c0.i64            = 0;
        c1.i64            = 1;
        c3.i64            = 3;
        const uint32_t k0 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::literal),
                0u,
                0u,
                0u,
                g.intern_const(c0, val_rep::i64),
                0u
            },
            {2u, 10}
        );
        const uint32_t k1 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::literal),
                0u,
                0u,
                0u,
                g.intern_const(c1, val_rep::i64),
                0u
            },
            {2u, 10}
        );
        const uint32_t k3 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::literal),
                0u,
                0u,
                0u,
                g.intern_const(c3, val_rep::i64),
                0u
            },
            {2u, 10}
        );
        const uint32_t j0 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_jump),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(pre_a),
                0u,
                0u,
                0u
            },
            {2u, 10}
        );
        assert(g.blocks[0].insts.push(arena, k0));
        assert(g.blocks[0].insts.push(arena, k1));
        assert(g.blocks[0].insts.push(arena, k3));
        assert(g.blocks[0].insts.push(arena, j0));

        // pre_a (bc=10, line=20) -> split_b (bc=10, line=20): acyclic split must not re-fire 20!
        const uint32_t nop_a = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::binary),
                val_rep::i64,
                static_cast<uint8_t>(binary_kind::add),
                static_cast<uint8_t>(ovf_policy::wrap),
                0u,
                0u,
                k0,
                k1
            },
            {10u, 20}
        );
        const uint32_t ja = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_jump),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(split_b),
                0u,
                0u,
                0u
            },
            {10u, 20}
        );
        assert(g.blocks[pre_a].insts.push(arena, nop_a));
        assert(g.blocks[pre_a].insts.push(arena, ja));

        const uint32_t nop_b = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::binary),
                val_rep::i64,
                static_cast<uint8_t>(binary_kind::add),
                static_cast<uint8_t>(ovf_policy::wrap),
                0u,
                0u,
                nop_a,
                k1
            },
            {10u, 20}
        );
        const uint32_t jb = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_jump),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(hdr_c),
                0u,
                0u,
                0u
            },
            {12u, 20}
        );
        assert(g.blocks[split_b].insts.push(arena, nop_b));
        assert(g.blocks[split_b].insts.push(arena, jb));
        assert(g.blocks[split_b].edge_args[0].push(arena, k0));

        // Single-line loop on line 30: hdr_c (bc=20) -> tramp_d (pure jump, bc=24) -> hdr_c.
        const uint32_t p_i = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::block_param),
                0u,
                static_cast<uint16_t>(hdr_c),
                0u,
                0u,
                0u
            },
            {20u, V16_NO_LINE}
        );
        assert(g.blocks[hdr_c].params.push(arena, p_i));
        const uint32_t inc = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::binary),
                val_rep::i64,
                static_cast<uint8_t>(binary_kind::add),
                static_cast<uint8_t>(ovf_policy::wrap),
                0u,
                0u,
                p_i,
                k1
            },
            {20u, 30}
        );
        const uint32_t cmp = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::compare),
                val_rep::bool_,
                static_cast<uint8_t>(cmp_pred::lt),
                static_cast<uint8_t>(val_rep::i64),
                0u,
                0u,
                inc,
                k3
            },
            {22u, 30}
        );
        const uint32_t br = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_branch),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(tramp_d),
                static_cast<uint16_t>(PRIM_RETURN_BB),
                cmp,
                0u
            },
            {24u, 30}
        );
        assert(g.blocks[hdr_c].insts.push(arena, inc));
        assert(g.blocks[hdr_c].insts.push(arena, cmp));
        assert(g.blocks[hdr_c].insts.push(arena, br));
        assert(g.blocks[hdr_c].edge_args[0].push(arena, inc));
        assert(g.blocks[hdr_c].edge_args[1].push(arena, inc));

        const uint32_t p_tr = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::block_param),
                0u,
                static_cast<uint16_t>(tramp_d),
                0u,
                0u,
                0u
            },
            {24u, V16_NO_LINE}
        );
        assert(g.blocks[tramp_d].params.push(arena, p_tr));
        // Synthetic ownership release_ref on split backedge trampoline must NOT emit a duplicate
        // V16_STEP_LINE_CHANGE stop on line 30.
        const uint32_t null_obj = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::obj_ref,
                static_cast<uint8_t>(const_kind::literal),
                0u,
                0u,
                0u,
                g.intern_const(c0, val_rep::obj_ref),
                0u
            },
            {2u, V16_NO_LINE}
        );
        const uint32_t tr_rel = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::release_ref),
                val_rep::void_,
                0u,
                0u,
                0u,
                0u,
                null_obj,
                0u
            },
            {24u, 30}
        );
        const uint32_t j_back = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_jump),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(hdr_c),
                0u,
                0u,
                0u
            },
            {24u, 30}
        );
        assert(g.blocks[tramp_d].insts.push(arena, tr_rel));
        assert(g.blocks[tramp_d].insts.push(arena, j_back));
        assert(g.blocks[tramp_d].edge_args[0].push(arena, p_tr));

        uint32_t line_events = 0u;
        int32_t  seq[8]{};
        struct ObsState {
            uint32_t* cnt;
            int32_t*  arr;
        } st{&line_events, seq};
        step_observer obs{};
        obs.ctx         = &st;
        obs.granularity = V16_STEP_LINE_CHANGE;
        obs.on_step = [](void* raw, uint32_t, uint8_t, prim_loc l, const step_cursor*) noexcept {
            auto* s = static_cast<ObsState*>(raw);
            if (*s->cnt < 8u) s->arr[*s->cnt] = l.py_lineno;
            *s->cnt += 1u;
            return V16_STEP_CONTINUE;
        };
        cutpoint_desc cp{};
        cp.resume_prim_pc = k0;
        step_cursor cur{};
        resume_host host{};
        host.on_host_prim = [](void*,
                               uint32_t,
                               const prim_node& n,
                               std::span<const uint32_t>,
                               val_slot*,
                               step_cursor*) noexcept -> int {
            return static_cast<prim_op>(n.op) == prim_op::release_ref ? 0 : -1;
        };
        const auto res = resume_boxed(g, cur, cp, host, &obs);
        assert(res.status == resume_status::returned && res.obj_ref == 3ULL);
        // Exact expected line stops: line 10 (once), line 20 (once, NOT twice across split_b!),
        // line 30 (3 times, once per loop iteration across pure jump trampoline!).
        assert(line_events == 5u);
        assert(seq[0] == 10 && seq[1] == 20 && seq[2] == 30 && seq[3] == 30 && seq[4] == 30);
        return line_events;
    };
    assert(run_stepping_graph(false) == run_stepping_graph(true));

    // Suite D: verify_graph monotonic LIFO critical-section order & stale-token spoofing controls.
    auto check_cs_order
        = [](
              uint16_t first_slot, uint16_t second_slot, bool cross_exit, bool spoof_stale_tok
          ) -> verify_err {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);
        ssa.begin_block(0u);
        const val<obj_ref> obj{ssa.bind_entry_param(0u, val_rep::obj_ref).id};
        if (!spoof_stale_tok) {
            const auto t0 = ssa.emit().critical_enter(obj, val<obj_ref>{UINT32_MAX}, first_slot);
            const auto t1 = ssa.emit().critical_enter(obj, val<obj_ref>{UINT32_MAX}, second_slot);
            if (cross_exit) {
                ssa.emit().critical_exit(t0);
                ssa.emit().critical_exit(t1);
            } else {
                ssa.emit().critical_exit(t1);
                ssa.emit().critical_exit(t0);
            }
        } else {
            const auto t_old = ssa.emit().critical_enter(obj, val<obj_ref>{UINT32_MAX}, 0u);
            ssa.emit().critical_exit(t_old);
            const auto t_new = ssa.emit().critical_enter(obj, val<obj_ref>{UINT32_MAX}, 0u);
            (void)t_new;
            ssa.emit().critical_exit(t_old);   // Stale token from already-closed critical section!
        }
        ssa.emit_return();
        assert(ssa.finalize());
        return verify_graph(g, nullptr, true).err;
    };
    assert(check_cs_order(0u, 1u, false, false) == verify_err::ok);
    assert(check_cs_order(0u, 1u, true, false) == verify_err::cs_unbalanced_or_escaped);
    assert(check_cs_order(1u, 0u, false, false) == verify_err::cs_unbalanced_or_escaped);
    assert(check_cs_order(0u, 0u, false, true) == verify_err::cs_unbalanced_or_escaped);

    // Negative controls: truncated extra_args span, GIL-mode volatile_locked invalid token,
    // and open critical_enter escaping across cutpoint-less deopt_continue.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const val<obj_ref> obj{ssa.bind_entry_param(0u, val_rep::obj_ref).id};
        // Truncated arg_pool on store_indexed (extra_u16 = 2, rhs = 999 > arg_pool.size()).
        (void)g.emit_inst(
            0u,
            prim_node{
                static_cast<uint8_t>(prim_op::store_indexed),
                val_rep::void_,
                0u,
                0u,
                0u,
                2u,
                obj.id,
                999u
            },
            {0u, 1}
        );
        ssa.emit_return();
        assert(ssa.finalize());
        assert(verify_graph(g, nullptr, false).err == verify_err::oom_or_corrupt_id);
    }
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const val<obj_ref> obj{ssa.bind_entry_param(0u, val_rep::obj_ref).id};
        (void)ssa.emit().load_field<int64_t>(
            obj, 0u, mem_order::volatile_locked, val<locked_tok>{0u}
        );
        ssa.emit_return();
        assert(ssa.finalize());
        assert(verify_graph(g, nullptr, false).err == verify_err::cs_unbalanced_or_escaped);
    }
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const val<obj_ref> obj{ssa.bind_entry_param(0u, val_rep::obj_ref).id};
        (void)ssa.emit().critical_enter(obj, val<obj_ref>{UINT32_MAX}, 0u);
        ssa.emit().deopt_continue(0u, V16_FAULT_CALLEE_EXC);   // Missing cutpoint while CS open!
        assert(ssa.finalize());
        assert(verify_graph(g, nullptr, true).err == verify_err::cs_unbalanced_or_escaped);
    }

    // Suite E: Rideau-Leroy post-regalloc symbolic location-map validator + 5 negative controls
    // across both TargetArch::ARM64 and TargetArch::X86_64.
    for (auto arch : {v16::substrate::TargetArch::ARM64, v16::substrate::TargetArch::X86_64}) {
        dct8::lexical_scope         scope;
        compile_arena               arena(scope);
        v16::substrate::MachProgram p(arena);
        p.num_params      = 2u;
        const uint16_t p0 = p.new_vreg(false);
        const uint16_t p1 = p.new_vreg(false);

        // Force real GPR spills (>16 simultaneously live non-remat GPRs), remat constants,
        // variable shift, C-ABI call, and preserve_most call.
        uint16_t live_g[22]{};
        for (int i = 0; i < 22; ++i) live_g[i] = p.add_imm(p0, (i + 1) * 7);
        const uint16_t rem_c = p.imm_i64(12345);
        const uint16_t sh_v  = p.bin_i64(v16::substrate::MachOp::ShlI64, live_g[0], p1);

        const uint16_t fn_cabi
            = p.add_const_u64(reinterpret_cast<uint64_t>(&dummy_cabi_helper_i64), "cabi");
        const uint16_t cargs[2] = {sh_v, rem_c};
        const uint16_t c_ret    = p.new_vreg(false);
        p.emit(
            v16::substrate::MachInst{
                .op            = v16::substrate::MachOp::CallConstPtrI64,
                .num_call_args = 2u,
                .dst           = c_ret,
                .const_idx     = fn_cabi,
                .call_arg_off  = p.push_call_args(cargs),
            }
        );
        const size_t call_inst_idx = p.insts.size() - 1u;

        const uint16_t fn_pm
            = p.add_const_u64(reinterpret_cast<uint64_t>(&dummy_pmost_helper_i64), "pmost");
        const uint16_t pm_ret = p.new_vreg(false);
        p.emit(
            v16::substrate::MachInst{
                .op            = v16::substrate::MachOp::CallConstPtrI64,
                .is_pmost_call = 1u,
                .num_call_args = 2u,
                .dst           = pm_ret,
                .const_idx     = fn_pm,
                .call_arg_off  = p.push_call_args(cargs),
            }
        );

        uint16_t acc = p.bin_i64(v16::substrate::MachOp::AddI64, c_ret, pm_ret);
        for (int i = 0; i < 22; ++i)
            acc = p.bin_i64(v16::substrate::MachOp::AddI64, acc, live_g[i]);
        acc = p.bin_i64(v16::substrate::MachOp::AddI64, acc, rem_c);
        p.emit(v16::substrate::MachInst{.op = v16::substrate::MachOp::RetI64, .lhs = acc});

        const auto                     spec = v16::substrate::get_arch_spec(arch);
        v16::substrate::CompileOptions opts{
            .simd_mode       = v16::substrate::default_simd_mode(arch),
            .allow_pmost_abi = true,
        };
        const char* verr = nullptr;
        assert(v16::substrate::detail::verify_mach_program(p, arch, opts, verr));

        v16::substrate::detail::AllocPlan base_plan(arena);
        v16::substrate::detail::allocate_registers(p, spec, opts, base_plan);
        assert(!arena.oom());
        assert(base_plan.num_spill_slots >= 2u);
        assert(v16::substrate::detail::validate_allocated_program(p, spec, opts, base_plan, verr));

        auto clone_plan = [&](v16::substrate::detail::AllocPlan& dst) {
            assert(dst.vregs.append({base_plan.vregs.data(), base_plan.vregs.size()}));
            assert(dst.remat_def.append({base_plan.remat_def.data(), base_plan.remat_def.size()}));
            assert(
                dst.call_saves.append({base_plan.call_saves.data(), base_plan.call_saves.size()})
            );
            assert(dst.layout.append({base_plan.layout.data(), base_plan.layout.size()}));
            dst.num_spill_slots     = base_plan.num_spill_slots;
            dst.max_call_save_slots = base_plan.max_call_save_slots;
            dst.max_out_stack_args  = base_plan.max_out_stack_args;
            dst.used_callee_gpr     = base_plan.used_callee_gpr;
            dst.used_callee_fpr     = base_plan.used_callee_fpr;
        };

        // Mutation E1: Force two simultaneously live spilled GPRs onto the same spill_offset.
        {
            v16::substrate::detail::AllocPlan bad(arena);
            clone_plan(bad);
            int first_sp = -1, second_sp = -1;
            for (int i = 0; i < 22; ++i) {
                const uint16_t v = live_g[i];
                if (bad.vregs[v].spilled && !bad.is_remat(v)) {
                    if (first_sp < 0)
                        first_sp = v;
                    else {
                        second_sp = v;
                        break;
                    }
                }
            }
            assert(first_sp >= 0 && second_sp >= 0);
            bad.vregs[static_cast<uint16_t>(second_sp)].spill_offset
                = bad.vregs[static_cast<uint16_t>(first_sp)].spill_offset;
            const char* e = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(p, spec, opts, bad, e));
            assert(e != nullptr);
        }

        // Mutation E2: Place a call-live vreg into caller-clobbered arg_gpr[0] and zero call_saves.
        {
            v16::substrate::detail::AllocPlan bad(arena);
            clone_plan(bad);
            bad.vregs[live_g[1]].spilled  = false;
            bad.vregs[live_g[1]].phys_reg = spec.arg_gprs[0];
            bad.call_saves[call_inst_idx] = {0u, 0u};
            const char* e                 = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(p, spec, opts, bad, e));
            assert(e != nullptr);
        }

        // Mutation E3 (X86_64): Place vreg live across ShlI64 into GPR[1] (rcx).
        if (arch == v16::substrate::TargetArch::X86_64) {
            v16::substrate::detail::AllocPlan bad(arena);
            clone_plan(bad);
            uint16_t victim = v16::substrate::kInvalidVReg;
            for (int i = 1; i < 22; ++i) {
                if (bad.vregs[live_g[i]].spilled && !bad.is_remat(live_g[i])) {
                    victim = live_g[i];
                    break;
                }
            }
            assert(victim != v16::substrate::kInvalidVReg);
            bad.vregs[victim].spilled  = false;
            bad.vregs[victim].phys_reg = 1u;   // rcx clobbered by ShlI64!
            bad.call_saves[call_inst_idx].gpr |= (1u << 1u);
            bad.max_call_save_slots += 2u;
            const char* e = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(p, spec, opts, bad, e));
            assert(e != nullptr);
        }

        // Mutation E4: Strip used_callee_gpr bit while a callee-saved GPR is allocated.
        {
            v16::substrate::detail::AllocPlan bad(arena);
            clone_plan(bad);
            assert(bad.used_callee_gpr != 0u);
            bad.used_callee_gpr = 0u;
            const char* e       = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(p, spec, opts, bad, e));
            assert(e != nullptr && std::strcmp(e, "REGALLOC_CALLEE_SAVE_MISSING") == 0);
        }

        // Mutation E5: Forge remat_def on entry parameter p0.
        {
            v16::substrate::detail::AllocPlan bad(arena);
            clone_plan(bad);
            bad.vregs[p0].spilled = true;
            bad.remat_def[p0]     = 0u;
            const char* e         = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(p, spec, opts, bad, e));
            assert(e != nullptr && std::strcmp(e, "REGALLOC_REMAT_INVALID") == 0);
        }

        // Mutation E6: Drop trailing instruction from plan.layout -> REGALLOC_LAYOUT_INVALID.
        {
            v16::substrate::detail::AllocPlan bad(arena);
            clone_plan(bad);
            assert(bad.layout.back().end > bad.layout.back().start);
            bad.layout.back().end -= 1u;
            const char* e = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(p, spec, opts, bad, e));
            assert(e != nullptr && std::strcmp(e, "REGALLOC_LAYOUT_INVALID") == 0);
        }

        // Mutation E7: Poison call_saves with non-allocatable scratch GPR or c_ret's phys_reg.
        {
            v16::substrate::detail::AllocPlan bad(arena);
            clone_plan(bad);
            bad.call_saves[call_inst_idx].gpr |= (1u << spec.scratch0_gpr);
            bad.max_call_save_slots += 2u;
            const char* e = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(p, spec, opts, bad, e));
            assert(e != nullptr && std::strcmp(e, "REGALLOC_CALL_SAVE_INVALID") == 0);
        }
        if (!base_plan.vregs[c_ret].spilled) {
            v16::substrate::detail::AllocPlan bad(arena);
            clone_plan(bad);
            bad.call_saves[call_inst_idx].gpr |= (1u << base_plan.vregs[c_ret].phys_reg);
            bad.max_call_save_slots += 2u;
            const char* e = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(p, spec, opts, bad, e));
            assert(e != nullptr && std::strcmp(e, "REGALLOC_CALL_SAVE_INVALID") == 0);
        }

        // Mutation E8 (X86_64): Assign ShlI64 dst (`sh_v`) to GPR[1] (rcx) -> REGALLOC_ILLEGAL_GPR.
        if (arch == v16::substrate::TargetArch::X86_64) {
            v16::substrate::detail::AllocPlan bad(arena);
            clone_plan(bad);
            bad.vregs[sh_v].spilled  = false;
            bad.vregs[sh_v].phys_reg = 1u;
            const char* e            = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(p, spec, opts, bad, e));
            assert(e != nullptr && std::strcmp(e, "REGALLOC_ILLEGAL_GPR") == 0);
        }

        // Mutation E9: Cyclic loop backedge clobbering a loop-live caller-saved GPR
        // (survives Pass 1 from entry edge, caught only after backedge join + redirty pass).
        {
            dct8::lexical_scope         lscope;
            compile_arena               larena(lscope);
            v16::substrate::MachProgram lp(larena);
            lp.num_params           = 2u;
            const uint16_t inv      = lp.new_vreg(false);
            const uint16_t cnt      = lp.new_vreg(false);
            const uint16_t loop_lbl = lp.new_label(), exit_lbl = lp.new_label();
            lp.mark(loop_lbl);
            // Use `inv` at loop head BEFORE the call inside the loop body!
            const uint16_t step_v = lp.bin_i64(v16::substrate::MachOp::AddI64, inv, cnt);
            const uint16_t lfn
                = lp.add_const_u64(reinterpret_cast<uint64_t>(&dummy_cabi_helper_i64), "cabi");
            const uint16_t largs[2] = {step_v, cnt};
            const uint16_t lret     = lp.new_vreg(false);
            lp.emit(
                v16::substrate::MachInst{
                    .op            = v16::substrate::MachOp::CallConstPtrI64,
                    .num_call_args = 2u,
                    .dst           = lret,
                    .const_idx     = lfn,
                    .call_arg_off  = lp.push_call_args(largs),
                }
            );
            const size_t lcall_idx = lp.insts.size() - 1u;
            lp.emit(
                v16::substrate::MachInst{
                    .op = v16::substrate::MachOp::MovReg, .dst = cnt, .lhs = lret
                }
            );
            lp.br_cmp_imm(v16::substrate::CondCode::Gt, cnt, 0, loop_lbl);
            lp.mark(exit_lbl);
            lp.emit(v16::substrate::MachInst{.op = v16::substrate::MachOp::RetI64, .lhs = cnt});

            const char* le = nullptr;
            assert(v16::substrate::detail::verify_mach_program(lp, arch, opts, le));
            v16::substrate::detail::AllocPlan lplan(larena);
            v16::substrate::detail::allocate_registers(lp, spec, opts, lplan);
            assert(v16::substrate::detail::validate_allocated_program(lp, spec, opts, lplan, le));

            // Move loop-invariant `inv` into an unused caller-clobbered allocatable GPR
            // with zero call_saves so Pass 1 succeeds and backedge + redirty catches the clobber.
            uint8_t caller_gpr = 0xFFu;
            for (uint8_t k = 0u; k < spec.num_alloc_gprs; ++k) {
                const uint8_t r = spec.alloc_gprs[k];
                if (((spec.callee_saved_gpr_mask >> r) & 1u) == 0u && r != lplan.vregs[cnt].phys_reg
                    && r != lplan.vregs[step_v].phys_reg && r != lplan.vregs[lret].phys_reg) {
                    caller_gpr = r;
                    break;
                }
            }
            assert(caller_gpr != 0xFFu);
            lplan.vregs[inv].spilled    = false;
            lplan.vregs[inv].phys_reg   = caller_gpr;
            lplan.call_saves[lcall_idx] = {0u, 0u};
            le                          = nullptr;
            assert(!v16::substrate::detail::validate_allocated_program(lp, spec, opts, lplan, le));
            assert(le != nullptr && std::strncmp(le, "REGALLOC_USE_CLOBBERED", 22) == 0);
        }
    }

    // Suite F: compile_metrics::spilled_vregs and frame_bytes exclude 0-stack-byte TPDE remat defs.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        val<int64_t> acc{ssa.bind_entry_param(0u, val_rep::i64).id};
        // >16 distinct immediate constants under live pressure trigger TPDE rematerialization
        // without allocating stack spill slots for the rematerialized constants.
        val<int64_t> k[20]{};
        for (int i = 0; i < 20; ++i) k[i] = ssa.emit().constant<int64_t>((i + 1) * 101);
        for (int i = 0; i < 20; ++i)
            acc = ssa.emit().binary(binary_kind::add, acc, k[i], ovf_policy::wrap);
        const val<any_rep> ret[1] = {acc};
        ssa.emit_return(ret);
        assert(ssa.finalize());

        lower_env    env{};
        lower_config cfg{};
        cfg.abi = entry_abi::c_scalar;
        compile_metrics                 cm{};
        v16::substrate::InspectArtifact insp{};
        auto*                           unit
            = compile_prim_unit(g, env, cfg, v16::substrate::host_arch(), nullptr, &cm, &insp);
        assert(unit != nullptr);
        uint32_t real_spills = 0u, remats = 0u;
        for (const auto& vi : insp.reg_alloc) {
            if (vi.spilled && vi.spill_offset >= 0)
                ++real_spills;
            else if (vi.spilled && vi.spill_offset < 0)
                ++remats;
        }
        assert(remats > 0u);
        assert(cm.spilled_vregs == real_spills);

        compile_metrics cm_no_insp{};
        auto*           unit_no_insp = compile_prim_unit(
            g, env, cfg, v16::substrate::host_arch(), nullptr, &cm_no_insp, nullptr
        );
        assert(unit_no_insp != nullptr);
        assert(cm_no_insp.spilled_vregs == cm.spilled_vregs);
        assert(cm_no_insp.frame_bytes == cm.frame_bytes);
        assert(cm_no_insp.pc_loc_count == cm.pc_loc_count);
        assert(cm_no_insp.hot_code_bytes == cm.hot_code_bytes);
        v16::substrate::release_unit_pin(unit_no_insp);
        v16::substrate::release_unit_pin(unit);
    }
}

void test_pr87_trampoline_spills_region_branch_and_invalid_vreg() {
    struct SpillCapture {
        uint32_t     calls = 0;
        uint32_t     cp_id = 0;
        uint32_t     len   = 0;
        v16_val_slot slots[24]{};
    };
    auto cap_cb = +[](const v16::substrate::deopt_spill_frame* f, void* raw) -> uint32_t {
        const uint32_t      cp = f->cutpoint_id, n = f->slot_count;
        const v16_val_slot* sl = f->live_slots;
        auto*               c  = static_cast<SpillCapture*>(raw);
        ++c->calls;
        c->cp_id = cp;
        c->len   = n;
        std::memset(c->slots, 0xCC, sizeof(c->slots));
        if (sl != nullptr && n <= 24u) {
            std::memcpy(c->slots, sl, static_cast<size_t>(n) * sizeof(v16_val_slot));
        }
        return 0;
    };

    // 1. Heavy GPR/FPR spill pressure + sparse unbound slots [0..24) + zero hot-frame inflation.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u, 24u);
        ssa.begin_block(0u);
        const val<int64_t> p_i{ssa.bind_entry_param(0u, val_rep::i64).id};
        const val<double>  p_f{ssa.bind_entry_param(1u, val_rep::f64).id};
        val<int64_t>       iv[18]{};
        val<double>        fv[18]{};
        for (int k = 0; k < 18; ++k) {
            const auto ci = ssa.emit().constant<int64_t>(k * 11 + 3);
            const auto cf = ssa.emit().constant<double>(static_cast<double>(k) * 0.5);
            iv[k]         = ssa.emit().binary<int64_t>(binary_kind::add, p_i, ci, ovf_policy::wrap);
            fv[k]         = ssa.emit().binary<double>(binary_kind::add, p_f, cf);
        }
        const auto c_f32   = ssa.emit().constant<float>(3.25f);
        const auto ovf_add = ssa.emit().binary<int64_t>(
            binary_kind::add, iv[17], p_i, ovf_policy::deopt_on_ovf, 0u
        );
        val<int64_t> isum = ovf_add;
        for (int k = 0; k < 17; ++k) {
            isum = ssa.emit().binary<int64_t>(binary_kind::add, isum, iv[k], ovf_policy::wrap);
        }
        val<double> fsum = fv[0];
        for (int k = 1; k < 18; ++k) {
            fsum = ssa.emit().binary<double>(binary_kind::add, fsum, fv[k]);
        }
        const auto         fcmp   = ssa.emit().compare<double>(cmp_pred::gt, fsum, p_f);
        const val<any_rep> ret[1] = {ssa.emit().select<int64_t>(fcmp, isum, p_i)};
        ssa.emit_return(ret);
        assert(ssa.finalize());

        slot_binding bnd[20]{};
        for (uint16_t k = 0; k < 9u; ++k) {
            bnd[k]      = {iv[k * 2u].id, static_cast<uint16_t>(k * 2u), val_rep::i64};
            bnd[9u + k] = {fv[k * 2u].id, static_cast<uint16_t>(k * 2u + 1u), val_rep::f64};
        }
        bnd[18] = {c_f32.id, 19u, val_rep::f32};
        bnd[19] = {iv[17].id, 23u, val_rep::i64};   // slots 18, 20, 21, 22 unbound!
        cutpoint_desc cp{};
        cp.cutpoint_id     = 0u;
        cp.resume_prim_pc  = ovf_add.id;
        cp.slot_map_offset = encode_slot_map(g, bnd);
        cp.slot_count      = 20u;
        assert(g.cutpoints.push_back(cp));

        SpillCapture cap{};
        lower_env    env{};
        env.on_deopt_spill_frame = cap_cb;
        env.deopt_ctx            = &cap;
        env.deopt_sentinel_i64   = -55555LL;
        lower_config cfg{};
        cfg.abi      = entry_abi::c_scalar;
        cfg.resume_g = &g;

        for (auto arch : {v16::substrate::TargetArch::ARM64, v16::substrate::TargetArch::X86_64}) {
            lower_result    lr{};
            compile_metrics cm{};
            auto*           u = compile_prim_unit(g, env, cfg, arch, &lr, &cm, nullptr);
            assert(lr.ok());
            if (arch == v16::substrate::host_arch()) {
                assert(u != nullptr && cm.spilled_vregs > 0u);
                assert(cm.frame_bytes < 768u);
                auto          fn = reinterpret_cast<int64_t (*)(int64_t, double)>(u->entry_ptrs[0]);
                const int64_t base_i = INT64_MAX - 500;
                assert(fn(base_i, 1.25) == -55555LL);
                assert(cap.calls == 1u && cap.len == 24u);
                for (uint16_t k = 0; k < 9u; ++k) {
                    const int64_t exp_i = base_i + (static_cast<int64_t>(k) * 22 + 3);
                    const double  exp_f = 1.25 + static_cast<double>(k * 2) * 0.5;
                    assert(cap.slots[k * 2u].i64 == exp_i);
                    assert(cap.slots[k * 2u + 1u].f64 == exp_f);
                }
                assert(std::bit_cast<float>(static_cast<uint32_t>(cap.slots[19].u64)) == 3.25f);
                assert(cap.slots[23].i64 == base_i + (17 * 11 + 3));
                const v16_val_slot z{};
                for (uint32_t u_idx : {18u, 20u, 21u, 22u}) {
                    assert(std::memcmp(&cap.slots[u_idx], &z, sizeof(z)) == 0);
                }
                v16::substrate::release_unit_pin(u);
            }
        }
    }

    // 2. region_branch arm-0 & arm-1 block_param resolution + ambiguous dual-arm rejection.
    for (int mode = 0; mode < 3; ++mode) {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        const uint32_t      bb0 = 0u, bb1 = 1u, bb2 = 2u;
        assert(g.ensure_block(bb2));
        auto mk_bp = [&](uint16_t b, uint16_t idx) {
            const uint32_t id = g.add_node(
                prim_node{
                    static_cast<uint8_t>(prim_op::constant),
                    val_rep::i64,
                    static_cast<uint8_t>(const_kind::block_param),
                    0u,
                    b,
                    idx,
                    0u,
                    0u
                },
                {0u, V16_NO_LINE}
            );
            assert(g.blocks[b].params.push(arena, id));
            return id;
        };
        const uint32_t p0 = mk_bp(0u, 0u), p1 = mk_bp(0u, 1u);
        const uint32_t bp1 = mk_bp(1u, 0u), bp2 = mk_bp(2u, 0u);

        const uint32_t cond = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::compare),
                val_rep::bool_,
                static_cast<uint8_t>(cmp_pred::gt),
                static_cast<uint8_t>(val_rep::i64),
                0u,
                0u,
                p0,
                p1
            },
            {2u, 1}
        );
        const uint32_t ovf = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::binary),
                val_rep::i64,
                static_cast<uint8_t>(binary_kind::add),
                static_cast<uint8_t>(ovf_policy::deopt_on_ovf),
                0u,
                0u,
                p0,
                p1
            },
            {4u, 1}
        );
        const uint16_t f_bb = static_cast<uint16_t>((mode == 2) ? bb1 : bb2);
        const uint32_t br   = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_branch),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(bb1),
                f_bb,
                cond,
                0u
            },
            {6u, 1}
        );
        assert(g.blocks[bb0].insts.push(arena, cond));
        assert(g.blocks[bb0].insts.push(arena, ovf));
        assert(g.blocks[bb0].insts.push(arena, br));
        assert(g.blocks[bb0].edge_args[0].push(arena, p0));
        assert(g.blocks[bb0].edge_args[1].push(arena, p1));

        for (uint32_t b : {bb1, bb2}) {
            assert(g.blocks[b].edge_args[0].push(arena, (b == bb1) ? bp1 : bp2));
            const uint32_t rj = g.add_node(
                prim_node{
                    static_cast<uint8_t>(prim_op::region_jump),
                    val_rep::void_,
                    0u,
                    0u,
                    PRIM_RETURN_BB,
                    0u,
                    0u,
                    0u
                },
                {8u, 1}
            );
            assert(g.blocks[b].insts.push(arena, rj));
        }

        const slot_binding sb[1] = {{(mode == 1) ? bp2 : bp1, 0u, val_rep::i64}};
        cutpoint_desc      cp{};
        cp.cutpoint_id     = 0u;
        cp.resume_prim_pc  = ovf;
        cp.slot_map_offset = encode_slot_map(g, sb);
        cp.slot_count      = 1u;
        assert(g.cutpoints.push_back(cp));

        SpillCapture cap{};
        lower_env    env{};
        env.on_deopt_spill_frame = cap_cb;
        env.deopt_ctx            = &cap;
        env.deopt_sentinel_i64   = -77LL;
        lower_config cfg{};
        cfg.abi          = entry_abi::c_scalar;
        cfg.run_verifier = false;
        cfg.resume_g     = &g;

        lower_result lr{};
        auto*        u = compile_prim_unit(g, env, cfg, v16::substrate::host_arch(), &lr);
        if (mode == 2) {
            assert(!lr.ok() && u == nullptr);
            assert(
                lr.error != nullptr && std::strcmp(lr.error, "UNRESOLVED_DEOPT_LIVE_VALUE") == 0
            );
        } else {
            assert(lr.ok() && u != nullptr);
            auto fn = reinterpret_cast<int64_t (*)(int64_t, int64_t)>(u->entry_ptrs[0]);
            assert(fn(INT64_MAX, 5) == -77LL);
            assert(cap.calls == 1u && cap.slots[0].i64 == ((mode == 0) ? INT64_MAX : 5));
            v16::substrate::release_unit_pin(u);
        }
    }

    // 3. Non-dominating kInvalidVReg in cutpoint slot_map hard-fails on ARM64 & X86_64.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        const uint32_t      bb0 = 0u, bb1 = 1u, bb2 = 2u;
        assert(g.ensure_block(bb2));
        const uint32_t p0 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::block_param),
                0u,
                0u,
                0u,
                0u,
                0u
            },
            {0u, V16_NO_LINE}
        );
        const uint32_t p1 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::constant),
                val_rep::i64,
                static_cast<uint8_t>(const_kind::block_param),
                0u,
                0u,
                1u,
                0u,
                0u
            },
            {0u, V16_NO_LINE}
        );
        assert(g.blocks[bb0].params.push(arena, p0));
        assert(g.blocks[bb0].params.push(arena, p1));

        const uint32_t cond = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::compare),
                val_rep::bool_,
                static_cast<uint8_t>(cmp_pred::gt),
                static_cast<uint8_t>(val_rep::i64),
                0u,
                0u,
                p0,
                p1
            },
            {2u, 1}
        );
        const uint32_t br = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::region_branch),
                val_rep::void_,
                0u,
                0u,
                static_cast<uint16_t>(bb1),
                static_cast<uint16_t>(bb2),
                cond,
                0u
            },
            {4u, 1}
        );
        assert(g.blocks[bb0].insts.push(arena, cond));
        assert(g.blocks[bb0].insts.push(arena, br));

        const uint32_t sib_def = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::binary),
                val_rep::i64,
                static_cast<uint8_t>(binary_kind::add),
                static_cast<uint8_t>(ovf_policy::wrap),
                0u,
                0u,
                p0,
                p1
            },
            {6u, 1}
        );
        assert(g.blocks[bb1].insts.push(arena, sib_def));
        assert(g.blocks[bb1].edge_args[0].push(arena, sib_def));
        assert(g.blocks[bb1].insts.push(
            arena,
            g.add_node(
                prim_node{
                    static_cast<uint8_t>(prim_op::region_jump),
                    val_rep::void_,
                    0u,
                    0u,
                    PRIM_RETURN_BB,
                    0u,
                    0u,
                    0u
                },
                {8u, 1}
            )
        ));

        // bb2 cutpoint illegally references sib_def from non-dominating sibling bb1!
        const uint32_t ovf2 = g.add_node(
            prim_node{
                static_cast<uint8_t>(prim_op::binary),
                val_rep::i64,
                static_cast<uint8_t>(binary_kind::add),
                static_cast<uint8_t>(ovf_policy::deopt_on_ovf),
                0u,
                0u,
                p0,
                p0
            },
            {10u, 1}
        );
        assert(g.blocks[bb2].insts.push(arena, ovf2));
        assert(g.blocks[bb2].edge_args[0].push(arena, ovf2));
        assert(g.blocks[bb2].insts.push(
            arena,
            g.add_node(
                prim_node{
                    static_cast<uint8_t>(prim_op::region_jump),
                    val_rep::void_,
                    0u,
                    0u,
                    PRIM_RETURN_BB,
                    0u,
                    0u,
                    0u
                },
                {12u, 1}
            )
        ));

        const slot_binding bad_sb[1] = {{sib_def, 0u, val_rep::i64}};
        cutpoint_desc      cp{};
        cp.cutpoint_id     = 0u;
        cp.resume_prim_pc  = ovf2;
        cp.slot_map_offset = encode_slot_map(g, bad_sb);
        cp.slot_count      = 1u;
        assert(g.cutpoints.push_back(cp));

        lower_env env{};
        env.on_deopt_spill_frame = cap_cb;
        lower_config cfg{};
        cfg.abi          = entry_abi::c_scalar;
        cfg.run_verifier = false;
        cfg.resume_g     = &g;
        for (auto arch : {v16::substrate::TargetArch::ARM64, v16::substrate::TargetArch::X86_64}) {
            lower_result lr{};
            auto*        u = compile_prim_unit(g, env, cfg, arch, &lr);
            assert(
                u == nullptr && !lr.ok() && lr.error != nullptr
                && std::strcmp(lr.error, "UNRESOLVED_DEOPT_LIVE_VALUE") == 0
            );
        }
    }
}


struct pr88_cs_state {
    uint16_t locked_slots[8]{};
    uint64_t locked_lhs[8]{};
    uint64_t locked_rhs[8]{};
    uint16_t unlocked_slots[8]{};
    uint32_t lock_cnt     = 0u;
    uint32_t unlock_cnt   = 0u;
    int      fail_slot    = -1;
    uint32_t fail_prim_pc = UINT32_MAX;
    uint64_t ret_val      = 0ULL;
};

int pr88_on_lock_cs(void* ctx, uint16_t slot, uint64_t lhs, uint64_t rhs, step_cursor*) noexcept {
    auto* st = static_cast<pr88_cs_state*>(ctx);
    if (static_cast<int>(slot) == st->fail_slot) return -1;
    if (st->lock_cnt < 8u) {
        st->locked_slots[st->lock_cnt] = slot;
        st->locked_lhs[st->lock_cnt]   = lhs;
        st->locked_rhs[st->lock_cnt]   = rhs;
        st->lock_cnt += 1u;
    }
    return 0;
}

int pr88_on_unlock_cs(void* ctx, uint16_t slot, step_cursor*) noexcept {
    auto* st = static_cast<pr88_cs_state*>(ctx);
    if (st->unlock_cnt < 8u) st->unlocked_slots[st->unlock_cnt++] = slot;
    return 0;
}

int pr88_host_prim(
    void*            ctx,
    uint32_t         node_id,
    const prim_node& n,
    std::span<const uint32_t>,
    val_slot* ssa_vals,
    step_cursor*
) noexcept {
    auto* st = static_cast<pr88_cs_state*>(ctx);
    if (node_id == st->fail_prim_pc) return -1;
    if (static_cast<prim_op>(n.op) == prim_op::binary
        && static_cast<binary_kind>(n.subop) == binary_kind::add) {
        ssa_vals[node_id].u64 = ssa_vals[n.lhs].u64 + ssa_vals[n.rhs].u64;
        return 0;
    }
    return -1;
}

int pr88_on_return(
    void* ctx, std::span<const val_slot> rvals, std::span<const val_rep>, uint64_t* out_obj
) noexcept {
    auto* st    = static_cast<pr88_cs_state*>(ctx);
    st->ret_val = rvals.empty() ? 0ULL : rvals[0].u64;
    *out_obj    = st->ret_val;
    return 0;
}

struct pr88_boundary_ctx {
    const prim_graph* resume_g    = nullptr;
    uint32_t          deopt_calls = 0u;
    uint32_t          last_cp     = UINT32_MAX;
    uint64_t          resumed_ret = 0ULL;
    uint32_t          mat_cnt     = 0u;
    int64_t           mat_sum     = 0;
};

int pr88_mat_virt(
    void* raw, const virt_obj_plan& p, const val_slot* fields, uint64_t* out_obj
) noexcept {
    auto* c = static_cast<pr88_boundary_ctx*>(raw);
    c->mat_cnt += 1u;
    int64_t acc = 0;
    for (uint16_t i = 0; i < p.field_count && fields != nullptr; ++i) acc += fields[i].i64;
    c->mat_sum = acc;
    *out_obj   = 0x550000ULL + static_cast<uint64_t>(acc);
    return 0;
}

uint32_t pr88_on_boundary_spill(
    const v16::substrate::deopt_spill_frame* f, void* raw_ctx
) noexcept {
    const uint32_t  cp_id = f->cutpoint_id, fault_kind = f->fault_kind, slot_count = f->slot_count;
    const val_slot* live_slots = f->live_slots;
    auto*           c          = static_cast<pr88_boundary_ctx*>(raw_ctx);
    c->deopt_calls += 1u;
    c->last_cp = cp_id;
    assert(c->resume_g != nullptr && cp_id < c->resume_g->cutpoints.size());

    val_slot    ext_slots[32]{};
    uint8_t     ext_bound[32]{};
    step_cursor cur{};
    cur.fault_kind       = static_cast<uint16_t>(fault_kind);
    cur.ext_locals       = ext_slots;
    cur.ext_assigned     = ext_bound;
    cur.ext_locals_count = 32u;
    for (uint32_t i = 0; i < slot_count && live_slots != nullptr; ++i) {
        if (i < V16_HOT_SLOTS) {
            cur.slots[i] = live_slots[i];
            cur.assigned_mask_lo |= (1u << i);
        } else if (i - V16_HOT_SLOTS < 32u) {
            ext_slots[i - V16_HOT_SLOTS] = live_slots[i];
            ext_bound[i - V16_HOT_SLOTS] = 1u;
        }
    }

    resume_host rhost{};
    rhost.ctx                 = c;
    rhost.on_materialize_virt = pr88_mat_virt;
    rhost.on_return
        = [](
              void* rctx, std::span<const val_slot> rv, std::span<const val_rep>, uint64_t* out
          ) noexcept -> int {
        auto* bc        = static_cast<pr88_boundary_ctx*>(rctx);
        bc->resumed_ret = rv.empty() ? 0ULL : rv[0].u64;
        *out            = bc->resumed_ret;
        return 0;
    };
    const resume_result rr
        = resume_boxed(*c->resume_g, cur, c->resume_g->cutpoints[cp_id], rhost, nullptr);
    assert(rr.status == resume_status::returned);
    return 0;
}

int64_t                   g_pr88_heap[16][4]{};
uint32_t                  g_pr88_heap_next = 0u;
[[maybe_unused]] uint32_t g_pr88_last_ctor = 0u;

void pr88_noop_rc(uint64_t) noexcept {}

uint32_t pr88_mock_commit_helper(
    uint32_t helper_id, const uint64_t* args, uint32_t argc, prim_call_out* out, void*
) {
    g_pr88_last_ctor   = helper_id & 0xFFFFu;
    const uint32_t idx = (g_pr88_heap_next++) & 15u;
    for (uint32_t i = 0; i < 4u; ++i) {
        g_pr88_heap[idx][i] = (i < argc) ? static_cast<int64_t>(args[i]) : 0;
    }
    out->status      = V16_STATUS_OK;
    out->rets[0].u64 = reinterpret_cast<uint64_t>(&g_pr88_heap[idx][0]);
    return V16_STATUS_OK;
}

void test_pr88_projection_sroa_verify_and_resume_boxed() {
    // 1. ownership.cpp:829 opt_to_resume_pc monotonicity + succ_bb <= b backedge truncation.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          resume_g(arena, 2u);
        graph_builder       b(resume_g);

        // bb0 (selected): branches to cold bb1 (unselected, shifts opt_g node IDs!) or hot bb2.
        b.set_block(0u);
        assert(resume_g.ensure_block(3u));
        auto add_entry_p = [&](uint16_t idx, val_rep rep) -> uint32_t {
            prim_node pn{};
            pn.op             = static_cast<uint8_t>(prim_op::constant);
            pn.rep            = rep;
            pn.subop          = static_cast<uint8_t>(const_kind::block_param);
            pn.aux_id         = 0u;
            pn.extra_u16      = idx;
            const uint32_t id = resume_g.add_node(pn, {0u, 1});
            assert(resume_g.blocks[0u].params.push(arena, id));
            return id;
        };
        const val<obj_ref> p_obj{add_entry_p(0u, val_rep::obj_ref)};
        const val<int64_t> p_lim{add_entry_p(1u, val_rep::i64)};
        const auto         c0        = b.constant<int64_t>(0);
        const auto         c1        = b.constant<int64_t>(1);
        const auto         pos       = b.compare<int64_t>(cmp_pred::gt, p_lim, c0);
        const val<any_rep> init_i[1] = {c0};
        prim_node          p_loop{};
        p_loop.op             = static_cast<uint8_t>(prim_op::constant);
        p_loop.rep            = val_rep::i64;
        p_loop.subop          = static_cast<uint8_t>(const_kind::block_param);
        p_loop.aux_id         = 2u;
        const uint32_t p_i_id = resume_g.add_node(p_loop, {8u, 3});
        assert(resume_g.blocks[2u].params.push(arena, p_i_id));
        b.region_branch(pos, 2u, 1u, init_i, {});
        assert(resume_g.blocks[1u].in_edges.push(arena, cfg_edge{0u, 1u}));
        assert(resume_g.blocks[2u].in_edges.push(arena, cfg_edge{0u, 0u}));

        // Cold bb1 (unselected): pads resume_g node IDs so opt_id != resume_prim_pc in bb2!
        b.set_block(1u);
        auto acc_pad = c0;
        for (int k = 0; k < 12; ++k) acc_pad = b.binary<int64_t>(binary_kind::add, acc_pad, c1);
        const val<any_rep> r1[1] = {acc_pad};
        b.emit_return(r1);

        // Hot loop bb2 (selected): guard BEFORE store_field, then loop backedge 2 -> 2!
        b.set_block(2u);
        const val<int64_t> p_i{p_i_id};
        const auto         in_b = b.compare<int64_t>(cmp_pred::lt, p_i, p_lim);
        b.guard_pred(in_b, 0u);   // cp 0 sits BEFORE store_field in bb2
        b.store_field<int64_t>(p_obj, 0u, p_i);
        const auto         next_i    = b.binary<int64_t>(binary_kind::add, p_i, c1);
        const auto         more      = b.compare<int64_t>(cmp_pred::lt, next_i, p_lim);
        const val<any_rep> back_i[1] = {next_i};
        b.region_branch(more, 2u, 3u, back_i, {});
        assert(resume_g.blocks[2u].in_edges.push(arena, cfg_edge{2u, 0u}));
        assert(resume_g.blocks[3u].in_edges.push(arena, cfg_edge{2u, 1u}));

        // Exit bb3 (selected): post-effect guard cp 1.
        b.set_block(3u);
        const auto     t_const       = b.constant<bool>(true);
        const uint32_t post_guard_pc = t_const.id;
        b.guard_pred(t_const, 1u);
        const val<any_rep> r3[1] = {p_lim};
        b.emit_return(r3);

        cutpoint_desc cp0{};
        cp0.cutpoint_id    = 0u;
        cp0.resume_prim_pc = in_b.id;
        cutpoint_desc cp1{};
        cp1.cutpoint_id    = 1u;
        cp1.resume_prim_pc = post_guard_pc;
        assert(resume_g.cutpoints.push_back(cp0) && resume_g.cutpoints.push_back(cp1));

        const uint8_t sel[4] = {1u, 0u, 1u, 1u};
        prim_graph*   opt_ok = project_opt_graph(resume_g, sel);
        assert(opt_ok != nullptr);
        // Valid side-effecting loop + monotone exit guard MUST pass verify_graph!
        assert(verify_graph(*opt_ok, &resume_g).ok());

        // Falsifying negative control: set cp1.resume_prim_pc BEFORE bb2's store_field in resume_g
        // (still > opt_g's store_field node index because bb1's 14 nodes were skipped!).
        opt_ok->cutpoints[1u].resume_prim_pc = in_b.id;
        assert(in_b.id > opt_ok->blocks[1u].insts.data[0]);
        const verify_report bad_mon = verify_graph(*opt_ok, &resume_g);
        assert(bad_mon.err == verify_err::exit_coords_non_monotone);
    }

    // 2. container.cpp:65 dominator SROA, escape invalidation, and cutpoint slot_map rewrite.
    {
        // 2a. Diamond sibling isolation + unchanged field survival across join.
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 0u);
        graph_builder       b(g);
        assert(g.ensure_block(3u));

        b.set_block(0u);
        prim_node cp_n{};
        cp_n.op    = static_cast<uint8_t>(prim_op::constant);
        cp_n.rep   = val_rep::bool_;
        cp_n.subop = static_cast<uint8_t>(const_kind::block_param);
        const val<bool> cond{g.add_node(cp_n, {0u, 1})};
        assert(g.blocks[0u].params.push(arena, cond.id));

        const auto         x0        = b.constant<int64_t>(10);
        const auto         y0        = b.constant<int64_t>(20);
        const val<any_rep> f_init[2] = {x0, y0};
        const auto         pt        = b.alloc_virt(1u, f_init);
        b.region_branch(cond, 1u, 2u);
        assert(g.blocks[1u].in_edges.push(arena, cfg_edge{0u, 0u}));
        assert(g.blocks[2u].in_edges.push(arena, cfg_edge{0u, 1u}));

        b.set_block(1u);   // Single-pred then-branch mutates field 0 to 99!
        const auto x99 = b.constant<int64_t>(99);
        b.store_field<int64_t>(pt, 0u, x99);
        b.region_jump(3u);
        assert(g.blocks[3u].in_edges.push(arena, cfg_edge{1u, 0u}));

        b.set_block(2u);   // Single-pred else-branch MUST read x0 (10), NEVER sibling x99!
        const auto rx_else   = b.load_field<int64_t>(pt, 0u);
        const auto keep_else = b.binary<int64_t>(binary_kind::add, rx_else, y0);
        // Cutpoint in bb2 references forwarded rx_else -> slot_map_bytes MUST rewrite to x0!
        const slot_binding sb2[1] = {{rx_else.id, 0u, val_rep::i64}};
        cutpoint_desc      cp2{};
        cp2.cutpoint_id     = 0u;
        cp2.resume_prim_pc  = keep_else.id;
        cp2.slot_map_offset = encode_slot_map(g, sb2);
        cp2.slot_count      = 1u;
        assert(g.cutpoints.push_back(cp2));
        const auto chk_else
            = b.binary<int64_t>(binary_kind::add, keep_else, y0, ovf_policy::deopt_on_ovf, 0u);
        b.region_jump(3u);
        assert(g.blocks[3u].in_edges.push(arena, cfg_edge{2u, 0u}));

        b.set_block(3u);   // Join block: field 1 (y0=20) is unchanged on both arms -> forwards!
        const auto         ry_join = b.load_field<int64_t>(pt, 1u);
        const val<any_rep> ret[1]  = {ry_join};
        b.emit_return(ret);

        compile_metrics m{};
        assert(sroa_containers(g, &m));
        assert(m.virt_allocs_elided == 1u);
        assert(g.nodes[keep_else.id].lhs == x0.id);
        assert(g.edge_args(3u, 0u)[0] == y0.id);
        (void)chk_else;

        slot_binding dec[1]{};
        assert(decode_slot_map(
            {g.slot_map_bytes.data(), g.slot_map_bytes.size()},
            g.cutpoints[0u].slot_map_offset,
            1u,
            dec
        ));
        assert(dec[0].ssa_val_id == x0.id);
    }
    {
        // 2b. Pre-commit store_field sync, ctor-aware commit_virt dedup, post-commit receiver
        // rewrite from pt (0x0) to h1, and native JIT execution without null-deref SIGSEGV!
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 0u);
        graph_builder       b(g);
        b.set_block(0u);
        const auto         x0        = b.constant<int64_t>(10);
        const auto         y0        = b.constant<int64_t>(55);
        const auto         x_pre     = b.constant<int64_t>(42);
        const val<any_rep> f_init[2] = {x0, y0};
        const auto         pt        = b.alloc_virt(1u, f_init);
        const auto         pt2       = b.alloc_virt(1u, f_init);
        b.store_field<int64_t>(pt, 0u, x_pre);            // Pre-commit virtual mutation -> syncs!
        const auto h1 = b.commit_virt(pt, 1u, f_init);    // Receives {42, 55}
        const auto h2 = b.commit_virt(pt, 1u, f_init);    // Same ctor + args -> deduplicates to h1!
        const auto c1 = b.commit_virt(pt2, 1u, f_init);   // ctor 1 on pt2
        const auto c2 = b.commit_virt(pt2, 2u, f_init);   // Distinct ctor 2 != 1 -> NOT deduped!
        for (uint32_t cid : {h1.id, h2.id, c1.id, c2.id})
            g.nodes[cid].policy |= MEM_PROVEN_ATOMIC_LEAF;
        const auto r_pre = b.load_field<int64_t>(h1, 0u);
        const auto x_mut = b.constant<int64_t>(777);
        b.store_field<int64_t>(h1, 0u, x_mut);                 // Clobbers committed heap handle!
        const auto rx_after = b.load_field<int64_t>(pt, 0u);   // Rewrites pt -> h1 (reads 777)!
        const auto ry_after = b.load_field<int64_t>(c2, 1u);   // Reads 55 from distinct c2
        const auto same_h   = b.compare<obj_ref>(cmp_pred::eq, h1, h2);
        const auto diff_h   = b.compare<obj_ref>(cmp_pred::ne, c1, c2);
        b.guard_pred(same_h, 0u);
        b.guard_pred(diff_h, 1u);
        const auto         s1     = b.binary<int64_t>(binary_kind::add, r_pre, rx_after);
        const auto         tot    = b.binary<int64_t>(binary_kind::add, s1, ry_after);
        const val<any_rep> ret[1] = {tot};
        b.emit_return(ret);

        cutpoint_desc cp0{}, cp1{};
        cp0.cutpoint_id = 0u, cp0.resume_prim_pc = same_h.id;
        cp1.cutpoint_id = 1u, cp1.resume_prim_pc = diff_h.id;
        assert(g.cutpoints.push_back(cp0) && g.cutpoints.push_back(cp1));

        compile_metrics m{};
        assert(sroa_containers(g, &m));
        assert(m.virt_commits_emitted == 3u);
        assert(g.nodes[same_h.id].lhs == h1.id && g.nodes[same_h.id].rhs == h1.id);
        assert(g.nodes[rx_after.id].lhs == h1.id);
        assert(materialize_ownership(g, false, &m));
        assert(verify_graph(g).ok());

        const field_desc fds[2] = {{0, 8u, 0u, 0u, 0u}, {8, 8u, 0u, 0u, 0u}};
        lower_env        env{};
        env.fields         = fds;
        env.direct_call_fn = pr88_mock_commit_helper;
        env.rc.incref_cabi = pr88_noop_rc;
        env.rc.decref_cabi = pr88_noop_rc;
        lower_config cfg{};
        cfg.abi      = entry_abi::c_scalar;
        cfg.qualname = "prim_test_pr88_sroa_commit_native";
        cfg.filename = "test_prim.py";
        lower_result lr{};
        auto*        unit = compile_prim_unit(g, env, cfg, v16::substrate::host_arch(), &lr);
        assert(lr.ok() && unit != nullptr);
        const auto fn = reinterpret_cast<int64_t (*)()>(unit->entry_ptrs[0]);
        assert(fn() == 42 + 777 + 55);
        v16::substrate::release_unit_pin(unit);
    }

    // 3. resume_boxed.cpp:449-458 host.on_lock_cs lifecycle + borrow_pin zero-clobber protection.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);

        // bb0: write_local(0, 10) -> jump bb1 -> read_local(0) + critical_enter(2, 5) + fault
        ssa.begin_block(0u);
        ssa.set_loc(0u, 1);
        const auto obj_a
            = ssa.emit().constant<obj_ref>(obj_ref{0xA1ULL}, borrow_kind::pinned_const);
        const auto obj_b
            = ssa.emit().constant<obj_ref>(obj_ref{0xB2ULL}, borrow_kind::pinned_const);
        const auto c10 = ssa.emit().constant<int64_t>(10);
        ssa.write_local(0u, 0u, c10);
        ssa.emit_jump(1u);

        ssa.begin_block(1u);
        ssa.seal_block(1u);
        ssa.set_loc(10u, 2);
        const auto ld_x = ssa.read_local(1u, 0u, val_rep::i64);   // borrow_pin(checked_local)
        const auto tok2 = ssa.emit().critical_enter(obj_a, obj_b, 2u);
        const auto tok5 = ssa.emit().critical_enter(obj_b, {}, 5u);
        // Host-evaluated u64 add (rep i64 ovf_on_deopt -> goes to on_host_prim on overflow!)
        const auto big  = ssa.emit().constant<int64_t>(INT64_MAX);
        const auto boom = ssa.emit().binary<int64_t>(
            binary_kind::add, {ld_x.id}, big, ovf_policy::deopt_on_ovf, 0u
        );
        ssa.emit().critical_exit(tok5);
        ssa.emit().critical_exit(tok2);
        const val<any_rep> r1[1] = {boom};
        ssa.emit_return(r1);

        ssa.begin_block(2u);
        ssa.seal_block(2u);
        ssa.set_loc(30u, 5);
        // Handler bb2 reads local 0 again (must still be 55 from cur.slots[0], NOT clobbered to 0!)
        const auto         h_x   = ssa.read_local(2u, 0u, val_rep::i64);
        const val<any_rep> r2[1] = {h_x};
        ssa.emit_return(r2);
        assert(ssa.finalize());
        assert(g.exc_ranges.push_back(exc_range{8u, 20u, 2u, 0u, 0u, 0u}));

        // Resume directly at bb1 head (c10 in bb0 was NOT in slot_map, so ssa_vals[ld_x.lhs] == 0,
        // while cur.slots[0] holds live local 55!).
        cutpoint_desc cp{};
        cp.cutpoint_id    = 0u;
        cp.resume_prim_pc = ld_x.id;
        cp.resume_ev_idx  = g.blocks[1u].ev_begin;
        cp.bc_offset      = 10u;

        step_cursor cur{};
        cur.slots[0].i64     = 55;
        cur.assigned_mask_lo = 1u;

        pr88_cs_state st{};
        st.fail_prim_pc = boom.id;   // Trigger unwind while CS 2 and CS 5 are open!
        resume_host host{};
        host.ctx          = &st;
        host.on_lock_cs   = pr88_on_lock_cs;
        host.on_unlock_cs = pr88_on_unlock_cs;
        host.on_host_prim = pr88_host_prim;
        host.on_return    = pr88_on_return;

        const resume_result rr = resume_boxed(g, cur, cp, host, nullptr);
        assert(rr.status == resume_status::returned && rr.obj_ref == 55ULL);
        assert(st.lock_cnt == 2u && st.locked_slots[0] == 2u && st.locked_slots[1] == 5u);
        assert(st.locked_lhs[0] == 0xA1ULL && st.locked_rhs[0] == 0xB2ULL);
        assert(st.locked_lhs[1] == 0xB2ULL && st.locked_rhs[1] == 0ULL);
        // Unwound into handler bb2 -> CS unlocked in strict LIFO order (5 then 2)!
        assert(st.unlock_cnt == 2u && st.unlocked_slots[0] == 5u && st.unlocked_slots[1] == 2u);
        assert(cur.active_cs_mask == 0u);

        // 3b. on_lock_cs failure (< 0) does NOT set active_cs_mask or unlock the failed CS slot.
        {
            step_cursor cur2{};
            cur2.slots[0].i64     = 55;
            cur2.assigned_mask_lo = 1u;
            pr88_cs_state st2{};
            st2.fail_slot     = 5;   // CS 2 succeeds, CS 5 fails (< 0) -> unwinds to handler bb2!
            resume_host host2 = host;
            host2.ctx         = &st2;
            const resume_result rr2 = resume_boxed(g, cur2, cp, host2, nullptr);
            assert(rr2.status == resume_status::returned && rr2.obj_ref == 55ULL);
            assert(st2.lock_cnt == 1u && st2.locked_slots[0] == 2u);
            assert(st2.unlock_cnt == 1u && st2.unlocked_slots[0] == 2u);
            assert(cur2.active_cs_mask == 0u);
        }

        // 3c. Direct slot_map-bound borrow_pin preserves non-zero value when lhs is unmapped,
        //     while loop-defined anchor borrow_pin legitimately updates from non-zero to 0!
        {
            dct8::lexical_scope s3;
            compile_arena       a3(s3);
            prim_graph          g3(a3, 0u);
            graph_builder       b3(g3);
            assert(g3.ensure_block(2u));

            b3.set_block(0u);
            prim_node unm{};
            unm.op    = static_cast<uint8_t>(prim_op::constant);
            unm.rep   = val_rep::i64;
            unm.subop = static_cast<uint8_t>(const_kind::block_param);
            const val<int64_t> unmapped_lhs{g3.add_node(unm, {0u, 1})};
            prim_node          bp0{};
            bp0.op  = static_cast<uint8_t>(prim_op::borrow_pin);
            bp0.rep = val_rep::i64;
            bp0.lhs = unmapped_lhs.id;
            bp0.rhs = UINT32_MAX;
            const val<int64_t> prebound_pin{g3.emit_inst(0u, bp0, {0u, 1})};
            const auto         c1    = b3.constant<int64_t>(1);
            const val<any_rep> j0[2] = {c1, prebound_pin};

            auto mk_lp = [&](uint16_t idx) -> val<int64_t> {
                prim_node pn{};
                pn.op             = static_cast<uint8_t>(prim_op::constant);
                pn.rep            = val_rep::i64;
                pn.subop          = static_cast<uint8_t>(const_kind::block_param);
                pn.aux_id         = 1u;
                pn.extra_u16      = idx;
                const uint32_t id = g3.add_node(pn, {4u, 2});
                assert(g3.blocks[1u].params.push(a3, id));
                return {id};
            };
            const auto p_cnt = mk_lp(0u);
            const auto p_acc = mk_lp(1u);
            b3.region_jump(1u, j0);

            b3.set_block(1u);
            prim_node bp_l{};
            bp_l.op  = static_cast<uint8_t>(prim_op::borrow_pin);
            bp_l.rep = val_rep::i64;
            bp_l.lhs = p_cnt.id;
            bp_l.rhs = UINT32_MAX;
            const val<int64_t> pin_loop{g3.emit_inst(1u, bp_l, {4u, 2})};
            const auto         n_acc     = b3.binary<int64_t>(binary_kind::add, p_acc, pin_loop);
            const auto         c0        = b3.constant<int64_t>(0);
            const auto         more      = b3.compare<int64_t>(cmp_pred::gt, pin_loop, c0);
            const auto         n_cnt     = b3.binary<int64_t>(binary_kind::sub, pin_loop, c1);
            const val<any_rep> back_a[2] = {n_cnt, n_acc};
            const val<any_rep> exit_a[1] = {n_acc};

            prim_node p_out_n{};
            p_out_n.op     = static_cast<uint8_t>(prim_op::constant);
            p_out_n.rep    = val_rep::i64;
            p_out_n.subop  = static_cast<uint8_t>(const_kind::block_param);
            p_out_n.aux_id = 2u;
            const val<int64_t> p_out{g3.add_node(p_out_n, {8u, 3})};
            assert(g3.blocks[2u].params.push(a3, p_out.id));
            b3.region_branch(more, 1u, 2u, back_a, exit_a);

            b3.set_block(2u);
            const val<any_rep> r_out[1] = {p_out};
            b3.emit_return(r_out);

            const slot_binding sb3[1] = {{prebound_pin.id, 0u, val_rep::i64}};
            cutpoint_desc      cp3{};
            cp3.resume_prim_pc  = prebound_pin.id;
            cp3.slot_map_offset = encode_slot_map(g3, sb3);
            cp3.slot_count      = 1u;
            step_cursor cur3{};
            cur3.slots[0].i64 = 77;
            pr88_cs_state st3{};
            resume_host   h3{};
            h3.ctx                  = &st3;
            h3.on_return            = pr88_on_return;
            const resume_result rr3 = resume_boxed(g3, cur3, cp3, h3, nullptr);
            assert(rr3.status == resume_status::returned && rr3.obj_ref == 78ULL);
        }
    }

    // 4. simplify.cpp sparse project_opt_graph + boundary cutpoint writeback + native JIT deopt!
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          resume_g(arena, 2u);
        resume_g.virt_count = 1u;
        graph_builder b(resume_g);
        assert(resume_g.ensure_block(2u));

        // bb0 (selected): f(x: i64, y: i64):
        //   pt = alloc_virt(vid=0, {x, y})
        //   sum = x + y
        //   if x >= 0: jump bb1 (selected hot return: sum * 2)
        //   else:      jump bb2 (UNSELECTED cold fallback: materializes pt, returns sum + 1000)
        b.set_block(0u);
        auto mk_ep = [&](uint16_t idx) -> val<int64_t> {
            prim_node pn{};
            pn.op             = static_cast<uint8_t>(prim_op::constant);
            pn.rep            = val_rep::i64;
            pn.subop          = static_cast<uint8_t>(const_kind::block_param);
            pn.aux_id         = 0u;
            pn.extra_u16      = idx;
            const uint32_t id = resume_g.add_node(pn, {0u, 10});
            assert(resume_g.blocks[0u].params.push(arena, id));
            return {id};
        };
        const auto         px         = mk_ep(0u);
        const auto         py         = mk_ep(1u);
        const val<any_rep> vfields[2] = {px, py};
        const auto         pt         = b.alloc_virt(7u, vfields);
        const auto         sum        = b.binary<int64_t>(binary_kind::add, px, py);
        const auto         c0         = b.constant<int64_t>(0);
        const auto         ok         = b.compare<int64_t>(cmp_pred::ge, px, c0);

        prim_node p2_n{};
        p2_n.op     = static_cast<uint8_t>(prim_op::constant);
        p2_n.rep    = val_rep::i64;
        p2_n.subop  = static_cast<uint8_t>(const_kind::block_param);
        p2_n.aux_id = 2u;
        const val<int64_t> p_cold{resume_g.add_node(p2_n, {12u, 20})};
        assert(resume_g.blocks[2u].params.push(arena, p_cold.id));

        const val<any_rep> cold_args[1] = {sum};
        b.region_branch(ok, 1u, 2u, {}, cold_args);
        assert(resume_g.blocks[1u].in_edges.push(arena, cfg_edge{0u, 0u}));
        assert(resume_g.blocks[2u].in_edges.push(arena, cfg_edge{0u, 1u}));

        b.set_block(1u);   // Hot selected block
        const auto         hot_res    = b.binary<int64_t>(binary_kind::add, sum, sum);
        const val<any_rep> hot_ret[1] = {hot_res};
        b.emit_return(hot_ret);

        b.set_block(2u);   // Cold unselected block: uses block param p_cold, dominating py, AND pt!
        const auto pt_ok = b.compare<obj_ref>(
            cmp_pred::ne, pt, b.constant<obj_ref>(obj_ref{0ULL}, borrow_kind::pinned_const)
        );
        b.guard_pred(pt_ok, 0u);
        const auto         c1000       = b.constant<int64_t>(1000);
        const auto         cold_tmp    = b.binary<int64_t>(binary_kind::add, p_cold, py);
        const auto         cold_res    = b.binary<int64_t>(binary_kind::add, cold_tmp, c1000);
        const val<any_rep> cold_ret[1] = {cold_res};
        b.emit_return(cold_ret);

        const size_t  orig_nodes  = resume_g.nodes.size();
        const size_t  orig_blocks = resume_g.blocks.size();
        const uint8_t sel_mask[3] = {1u, 1u, 0u};
        prim_graph*   opt_g       = project_opt_graph(resume_g, sel_mask);
        assert(opt_g != nullptr);
        // Source nodes and blocks stay 100% immutable while boundary cutpoint 0 is written back!
        assert(resume_g.nodes.size() == orig_nodes && resume_g.blocks.size() == orig_blocks);
        assert(resume_g.cutpoints.size() == 1u && opt_g->cutpoints.size() == 1u);
        assert(resume_g.cutpoints[0u].virt_obj_count == 1u);
        assert(opt_g->nodes.size() < resume_g.nodes.size());

        compile_metrics metrics{};
        assert(simplify_graph(*opt_g, &metrics));
        assert(sroa_containers(*opt_g, &metrics));
        assert(materialize_ownership(*opt_g, false, &metrics));
        assert(verify_graph(*opt_g, &resume_g).ok());

        pr88_boundary_ctx bctx{};
        bctx.resume_g = &resume_g;
        lower_env env{};
        env.direct_call_fn       = pr88_mock_commit_helper;
        env.on_deopt_spill_frame = pr88_on_boundary_spill;
        env.deopt_ctx            = &bctx;
        env.deopt_sentinel_i64   = -999999LL;

        lower_config cfg{};
        cfg.abi      = entry_abi::c_scalar;
        cfg.resume_g = &resume_g;
        cfg.qualname = "prim_test_pr88_sparse_boundary";
        cfg.filename = "test_prim.py";

        // Dual-ISA verification: ARM64 dry-run + host native execution!
        for (auto arch : {v16::substrate::TargetArch::ARM64, v16::substrate::TargetArch::X86_64}) {
            lower_result lr{};
            auto*        u = compile_prim_unit(*opt_g, env, cfg, arch, &lr);
            assert(lr.ok());
            if (u != nullptr) v16::substrate::release_unit_pin(u);
        }

        lower_result host_lr{};
        auto*        unit
            = compile_prim_unit(*opt_g, env, cfg, v16::substrate::host_arch(), &host_lr, &metrics);
        assert(host_lr.ok() && unit != nullptr && unit->entry_ptrs[0] != nullptr);

        using fn_t    = int64_t (*)(int64_t, int64_t);
        const auto fn = reinterpret_cast<fn_t>(unit->entry_ptrs[0]);

        // Hot path (x = 12 >= 0, y = 30): runs 100% natively -> (12 + 30) * 2 = 84, 0 deopts!
        assert(fn(12, 30) == 84);
        assert(bctx.deopt_calls == 0u && bctx.mat_cnt == 0u);

        // Cold boundary path (x = -5 < 0, y = 30): native exits via synthesized boundary cutpoint 0
        // -> spills p_cold=(x+y)=25, dominating py=30, and virtual pt fields (-5, 30) ->
        // resume_boxed materializes pt (mat_sum = 25) and returns 25 + 30 + 1000 = 1055!
        assert(fn(-5, 30) == -999999LL);
        assert(bctx.deopt_calls == 1u && bctx.last_cp == 0u);
        assert(bctx.mat_cnt == 1u && bctx.mat_sum == 25);
        assert(bctx.resumed_ret == 1055ULL);

        v16::substrate::release_unit_pin(unit);

        const size_t  cp_cnt_after = resume_g.cutpoints.size();
        const size_t  sm_sz_after  = resume_g.slot_map_bytes.size();
        const uint8_t bad_sel0[3]  = {0u, 1u, 1u};
        assert(project_opt_graph(resume_g, bad_sel0) == nullptr);
        assert(
            resume_g.cutpoints.size() == cp_cnt_after
            && resume_g.slot_map_bytes.size() == sm_sz_after
        );
    }

    // 5. Blind-review P0/P1 regressions:
    //    5a. split_branch_edge forward trampoline (0 -> 3 -> 1, 1 < 3) preserves min_pc, while
    //        boundary deopt_continue to an earlier cold block (2 -> 1) passes unless forged!
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 0u);
        graph_builder       b(g);
        assert(g.ensure_block(2u));
        b.set_block(0u);
        prim_node p0_n{};
        p0_n.op    = static_cast<uint8_t>(prim_op::constant);
        p0_n.rep   = val_rep::obj_ref;
        p0_n.subop = static_cast<uint8_t>(const_kind::block_param);
        const val<obj_ref> p_obj{g.add_node(p0_n, {0u, 1})};
        assert(g.blocks[0u].params.push(arena, p_obj.id));
        const auto c1     = b.constant<int64_t>(1);
        const auto t_c    = b.constant<bool>(true);
        const auto pre_pc = c1.id;
        b.store_field<int64_t>(p_obj, 0u, c1);   // Side effect in bb0!
        b.region_branch(t_c, 1u, 2u);
        assert(g.blocks[1u].in_edges.push(arena, cfg_edge{0u, 0u}));
        assert(g.blocks[2u].in_edges.push(arena, cfg_edge{0u, 1u}));

        b.set_block(1u);
        const auto ok1 = b.constant<bool>(true);
        b.guard_pred(ok1, 0u);
        const val<any_rep> r1[1] = {c1};
        b.emit_return(r1);

        b.set_block(2u);
        const val<any_rep> r2[1] = {c1};
        b.emit_return(r2);

        // Split forward edge 0 -> 1 through newly allocated bb3 (so edge 3 -> 1 has 1 < 3!).
        const uint32_t tramp_bb = g.split_branch_edge(0u, 0u, 1u);
        assert(tramp_bb == 3u);

        cutpoint_desc cp0{};
        cp0.cutpoint_id    = 0u;
        cp0.resume_prim_pc = ok1.id;
        assert(g.cutpoints.push_back(cp0));
        assert(verify_graph(g).ok());

        // Non-monotone resume_prim_pc across forward trampoline 3 -> 1 MUST be rejected!
        g.cutpoints[0u].resume_prim_pc = pre_pc;
        assert(verify_graph(g).err == verify_err::exit_coords_non_monotone);

        // Project keeping {0, 2, 3} with bb1 unselected (boundary deopt to earlier bb1 < bb3):
        g.cutpoints[0u].resume_prim_pc = ok1.id;
        const uint8_t sel_tramp[4]     = {1u, 0u, 1u, 1u};
        prim_graph*   proj             = project_opt_graph(g, sel_tramp);
        assert(proj != nullptr);
        assert(verify_graph(*proj, &g).ok());
        // Forging the synthesized boundary cutpoint resume_prim_pc MUST fail verify_graph!
        proj->cutpoints[1u].resume_prim_pc = pre_pc;
        assert(verify_graph(*proj, &g).err == verify_err::exit_coords_non_monotone);
    }
    //    5b. borrow_pin-aliased alloc_virt + hot store_field(alias) + V16_HOT_SLOTS=16 alignment
    //        + diamond join out_locals recovery across native JIT & resume_boxed!
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        // local_count = 15 -> next_slot starts at 15, so 2-field virt_obj_plan MUST align to 16!
        prim_graph resume_g(arena, 15u);
        resume_g.virt_count = 1u;
        slot_ssa_builder ssa(resume_g, 15u, 4u);

        ssa.begin_block(0u);
        ssa.set_loc(0u, 1);
        const auto         px     = ssa.bind_entry_param(0u, val_rep::i64);
        const auto         py     = ssa.bind_entry_param(1u, val_rep::i64);
        const val<any_rep> vf0[2] = {px, py};
        const auto         pt     = ssa.emit().alloc_virt(9u, vf0);
        const auto         alias  = ssa.emit().borrow_pin(pt);
        const auto         c100   = ssa.emit().constant<int64_t>(100);
        const auto         x_upd  = ssa.emit().binary<int64_t>(binary_kind::add, {px.id}, c100);
        // Mutate virtual field 0 through borrow_pin alias on hot path!
        ssa.emit().store_field<int64_t>(alias, 0u, x_upd);
        const auto c0  = ssa.emit().constant<int64_t>(0);
        const auto pos = ssa.emit().compare<int64_t>(cmp_pred::ge, {py.id}, c0);
        ssa.emit_branch(pos, 1u, 2u);

        // Hot diamond arms bb1 & bb2 write distinct values to local slot 2 -> joins at bb3!
        ssa.begin_block(1u);
        ssa.seal_block(1u);
        const auto c10 = ssa.emit().constant<int64_t>(10);
        ssa.write_local(1u, 2u, c10);
        ssa.emit_jump(3u);

        ssa.begin_block(2u);
        ssa.seal_block(2u);
        const auto c20 = ssa.emit().constant<int64_t>(20);
        ssa.write_local(2u, 2u, c20);
        ssa.emit_jump(3u);

        // Hot join bb3: branches to hot return bb4 (x >= 0) or unselected cold bb5 (x < 0).
        ssa.begin_block(3u);
        ssa.seal_block(3u);
        const auto hot_ok = ssa.emit().compare<int64_t>(cmp_pred::ge, {px.id}, c0);
        ssa.emit_branch(hot_ok, 4u, 5u);

        ssa.begin_block(4u);
        ssa.seal_block(4u);
        const auto jloc_hot = ssa.read_local(4u, 2u, val_rep::i64);
        const auto hot_sum  = ssa.emit().binary<int64_t>(binary_kind::add, {px.id}, {jloc_hot.id});
        const val<any_rep> hret[1] = {hot_sum};
        ssa.emit_return(hret);

        // Cold unselected bb5: uses borrow_pin alias (NOT pt directly!) AND reads joined local 2!
        ssa.begin_block(5u);
        ssa.seal_block(5u);
        const auto null_ref
            = ssa.emit().constant<obj_ref>(obj_ref{0ULL}, borrow_kind::pinned_const);
        const auto alias_ok = ssa.emit().compare<obj_ref>(cmp_pred::ne, alias, null_ref);
        ssa.emit().guard_pred(alias_ok, 0u);
        const auto jloc_cold = ssa.read_local(5u, 2u, val_rep::i64);
        const auto c500      = ssa.emit().constant<int64_t>(500);
        const auto cres      = ssa.emit().binary<int64_t>(binary_kind::add, {jloc_cold.id}, c500);
        const val<any_rep> cret[1] = {cres};
        ssa.emit_return(cret);
        assert(ssa.finalize());

        cutpoint_desc cp0{};
        cp0.cutpoint_id    = 0u;
        cp0.resume_prim_pc = alias_ok.id;
        assert(resume_g.cutpoints.push_back(cp0));

        const uint8_t sel_mask[6] = {1u, 1u, 1u, 1u, 1u, 0u};
        prim_graph*   opt_g       = project_opt_graph(resume_g, sel_mask);
        assert(opt_g != nullptr);
        assert(resume_g.cutpoints.size() == 2u);
        const auto& bcp = resume_g.cutpoints[1u];
        assert(bcp.virt_obj_count == 1u && bcp.virt_plans[0].field_start >= V16_HOT_SLOTS);

        compile_metrics metrics{};
        assert(simplify_graph(*opt_g, &metrics));
        assert(sroa_containers(*opt_g, &metrics));
        // Virtual pt + hot store_field(alias) MUST be completely elided on hot path!
        assert(metrics.virt_allocs_elided == 1u && metrics.virt_commits_emitted == 0u);
        assert(materialize_ownership(*opt_g, false, &metrics));
        assert(verify_graph(*opt_g, &resume_g).ok());

        pr88_boundary_ctx bctx{};
        bctx.resume_g           = &resume_g;
        const field_desc fds[2] = {{0, 8u, 0u, 0u, 0u}, {8, 8u, 0u, 0u, 0u}};
        lower_env        env{};
        env.fields               = fds;
        env.on_deopt_spill_frame = pr88_on_boundary_spill;
        env.deopt_ctx            = &bctx;
        env.deopt_sentinel_i64   = -888888LL;
        lower_config cfg{};
        cfg.abi      = entry_abi::c_scalar;
        cfg.resume_g = &resume_g;
        cfg.qualname = "prim_test_pr88_alias_align_join";
        cfg.filename = "test_prim.py";

        lower_result hlr{};
        auto*        unit = compile_prim_unit(*opt_g, env, cfg, v16::substrate::host_arch(), &hlr);
        assert(hlr.ok() && unit != nullptr);
        const auto fn = reinterpret_cast<int64_t (*)(int64_t, int64_t)>(unit->entry_ptrs[0]);

        // Hot path (x = 7 >= 0, y = -3 < 0 -> bb2 sets slot 2 = 20): returns 7 + 20 = 27!
        assert(fn(7, -3) == 27);
        assert(bctx.deopt_calls == 0u);

        // Cold exit (x = -4 < 0, y = 5 >= 0 -> bb1 sets slot 2 = 10):
        // x_upd = -4 + 100 = 96, y = 5 -> mat_sum = 101 (aligned at ext_locals slot 16!),
        // and cold read_local(slot 2) recovers joined value 10 -> returns 10 + 500 = 510!
        assert(fn(-4, 5) == -888888LL);
        assert(bctx.deopt_calls == 1u && bctx.mat_cnt == 1u && bctx.mat_sum == 101);
        assert(bctx.resumed_ret == 510ULL);

        v16::substrate::release_unit_pin(unit);
    }
}

struct pr90_call_ctx {
    uint8_t  callee_detached  = 0u;
    uint32_t relay_calls      = 0u;
    uint32_t span_acq_calls   = 0u;
    uint32_t span_rel_calls   = 0u;
    uint16_t active_spans     = 0u;
    uint32_t deopt_calls      = 0u;
    uint32_t last_fault       = 0u;
    int64_t  force_relay_mode = 0;   // 0 => rejoin OK, 1 => BOXED, 2 => EXC
};

/// Cold 4-status direct-call relay callback for PR #90 tests.
uint32_t pr90_direct_relay(
    uint32_t call_id, const uint64_t* args, uint32_t argc, prim_call_out* out, void* raw_ctx
) noexcept {
    auto* ctx = static_cast<pr90_call_ctx*>(raw_ctx);
    ctx->relay_calls += 1u;
    assert((call_id & 0x80000000u) != 0u && argc == 1u && out != nullptr);
    const auto x = static_cast<int64_t>(args[0]);
    if (ctx->force_relay_mode == 2) {
        out->status = V16_STATUS_EXC;
        return V16_STATUS_EXC;
    }
    if (ctx->force_relay_mode == 1) {
        out->status          = V16_STATUS_BOXED;
        out->rets[0].obj_ref = 0xBEEF0000ULL + static_cast<uint64_t>(x);
        return V16_STATUS_BOXED;
    }
    out->status      = V16_STATUS_OK;
    out->rets[0].i64 = x + 1;
    out->rets[1].i64 = x * 2;
    out->rets[2].i64 = x - 3;
    return V16_STATUS_OK;
}

/// Mock PEP 3118 span acquisition callback for PR #90 tests.
int32_t pr90_span_acq(
    void* slot_mem, uint64_t obj, uint32_t slot, uint32_t, void* raw_ctx
) noexcept {
    auto* ctx = static_cast<pr90_call_ctx*>(raw_ctx);
    if (obj == 0xBADULL) return -1;
    if (slot_mem) *static_cast<uint32_t*>(slot_mem) = slot;
    ctx->span_acq_calls += 1u;
    ctx->active_spans |= static_cast<uint16_t>(1u << slot);
    return 0;
}

void pr90_span_rel(void* slot_mem, void* raw_ctx) noexcept {
    auto*          ctx  = static_cast<pr90_call_ctx*>(raw_ctx);
    const uint32_t slot = slot_mem ? *static_cast<const uint32_t*>(slot_mem) : 0u;
    ctx->span_rel_calls += 1u;
    ctx->active_spans = static_cast<uint16_t>(ctx->active_spans & ~(1u << slot));
}

uint32_t pr90_on_deopt(const v16::substrate::deopt_spill_frame* f, void* raw_ctx) noexcept {
    auto* ctx = static_cast<pr90_call_ctx*>(raw_ctx);
    ctx->deopt_calls += 1u;
    ctx->last_fault = f->fault_kind;
    return 0;
}

/// Verify 4-status multi-return direct calls, span hooks, and dual-ISA memory barriers.
void test_pr90_4status_direct_calls_spans_and_mem_barriers() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    pr90_call_ctx       ctx{};

    // 1. Compile 3-tuple prim_status_out callee: triple(x) -> (x + 1, x * 2, x - 3)
    prim_graph    callee_g(arena, 1u);
    graph_builder cb(callee_g);
    cb.set_block(0u);
    prim_node p_x_n{};
    p_x_n.op    = static_cast<uint8_t>(prim_op::constant);
    p_x_n.rep   = val_rep::i64;
    p_x_n.subop = static_cast<uint8_t>(const_kind::block_param);
    const val<int64_t> px{callee_g.add_node(p_x_n, {0u, 1})};
    assert(callee_g.blocks[0u].params.push(arena, px.id));
    const auto         r0       = cb.binary<int64_t>(binary_kind::add, px, cb.constant<int64_t>(1));
    const auto         r1       = cb.binary<int64_t>(binary_kind::mul, px, cb.constant<int64_t>(2));
    const auto         r2       = cb.binary<int64_t>(binary_kind::sub, px, cb.constant<int64_t>(3));
    const val<any_rep> crets[3] = {r0, r1, r2};
    cb.emit_return(crets);

    lower_env cenv{};
    cenv.detached_flag_addr = &ctx.callee_detached;
    lower_config ccfg{};
    ccfg.abi      = entry_abi::prim_status_out;
    ccfg.qualname = "pr90_triple_callee";
    lower_result clr{};
    auto* callee_unit = compile_prim_unit(callee_g, cenv, ccfg, v16::substrate::host_arch(), &clr);
    assert(clr.ok() && callee_unit != nullptr);

    // 2. Compile caller invoking triple(x) via direct_callees[0], unpacking 3 tuple slots with
    //    acquire loads, release-storing sum, acquiring/releasing span slot 2, and returning sum.
    prim_graph    caller_g(arena, 2u);
    graph_builder b(caller_g);
    b.set_block(0u);
    auto add_ep = [&](uint16_t idx, val_rep rep) -> uint32_t {
        prim_node pn{};
        pn.op             = static_cast<uint8_t>(prim_op::constant);
        pn.rep            = rep;
        pn.subop          = static_cast<uint8_t>(const_kind::block_param);
        pn.aux_id         = 0u;
        pn.extra_u16      = idx;
        const uint32_t id = caller_g.add_node(pn, {0u, 10});
        assert(caller_g.blocks[0u].params.push(arena, id));
        return id;
    };
    const val<obj_ref> p_buf{add_ep(0u, val_rep::obj_ref)};
    const val<int64_t> p_in{add_ep(1u, val_rep::i64)};

    const auto         sp_tok       = b.span_acquire(p_buf, 2u, 0u, 0u);
    const val<any_rep> call_args[1] = {p_in};
    const auto         tup          = b.call_direct<obj_ref>(0u, call_args, 1u);
    caller_g.nodes[tup.id].policy |= MEM_PROVEN_ATOMIC_LEAF;
    const auto a0  = b.load_field<int64_t>(tup, 0u, mem_order::acquire);
    const auto a1  = b.load_field<int64_t>(tup, 1u, mem_order::acquire);
    const auto a2  = b.load_field<int64_t>(tup, 2u, mem_order::acquire);
    const auto s01 = b.binary<int64_t>(binary_kind::add, a0, a1);
    const auto tot = b.binary<int64_t>(binary_kind::add, s01, a2);
    b.store_field<int64_t>(p_buf, 0u, tot, mem_order::release);
    b.span_release(sp_tok);
    const val<any_rep> hrets[1] = {tot};
    b.emit_return(hrets);

    cutpoint_desc cp0{}, cp1{};
    cp0.cutpoint_id = 0u, cp0.resume_prim_pc = sp_tok.id;
    cp1.cutpoint_id = 1u, cp1.resume_prim_pc = tup.id, cp1.active_span_mask = (1u << 2u);
    assert(caller_g.cutpoints.push_back(cp0) && caller_g.cutpoints.push_back(cp1));
    assert(verify_graph(caller_g).ok());

    const field_desc fds[3] = {
        {0, 8u, 0u, 0u, 0u},
        {static_cast<int32_t>(sizeof(val_slot)), 8u, 0u, 0u, 0u},
        {static_cast<int32_t>(2u * sizeof(val_slot)), 8u, 0u, 0u, 0u},
    };
    const direct_callee_desc dcs[1] = {
        {reinterpret_cast<uint64_t>(callee_unit->entry_ptrs[0]), 1u, 3u},
    };
    lower_env env{};
    env.fields               = fds;
    env.direct_callees       = dcs;
    env.direct_call_fn       = pr90_direct_relay;
    env.span_slot_bytes      = 8u;
    env.span_acquire_slot_fn = pr90_span_acq;
    env.span_release_slot_fn = pr90_span_rel;
    env.on_deopt_spill_frame = pr90_on_deopt;
    env.deopt_ctx            = &ctx;
    env.deopt_sentinel_i64   = -555555LL;

    lower_config cfg{};
    cfg.abi      = entry_abi::c_scalar;
    cfg.qualname = "pr90_tuple_caller";

    // Cross-ISA ARM64 dry-run verifies "dmb ish" emission & zero nops; x86_64 verifies zero nops.
    for (auto arch : {v16::substrate::TargetArch::ARM64, v16::substrate::TargetArch::X86_64}) {
        lower_result                    dlr{};
        v16::substrate::InspectArtifact insp{};
        auto* du = compile_prim_unit(caller_g, env, cfg, arch, &dlr, nullptr, &insp);
        assert(dlr.ok());
        bool saw_dmb = false;
        for (const auto& ins : insp.disasm) {
            assert(ins.mnemonic.find("nop") == std::string::npos);
            if (ins.mnemonic == "dmb ish") saw_dmb = true;
        }
        if (arch == v16::substrate::TargetArch::ARM64) assert(saw_dmb);
        if (du != nullptr) v16::substrate::release_unit_pin(du);
    }

    lower_result hlr{};
    auto* caller_unit = compile_prim_unit(caller_g, env, cfg, v16::substrate::host_arch(), &hlr);
    assert(hlr.ok() && caller_unit != nullptr);
    using caller_fn_t    = int64_t (*)(uint64_t, int64_t);
    const auto caller_fn = reinterpret_cast<caller_fn_t>(caller_unit->entry_ptrs[0]);

    int64_t    out_box = 0;
    const auto buf_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&out_box));

    // A. Direct native 3-tuple execution: (10+1) + (10*2) + (10-3) = 38, 0 relay calls, 0 deopts!
    assert(caller_fn(buf_ptr, 10) == 38 && out_box == 38);
    assert(ctx.relay_calls == 0u && ctx.deopt_calls == 0u);
    assert(ctx.span_acq_calls == 1u && ctx.span_rel_calls == 1u && ctx.active_spans == 0u);

    // B. Detached callee -> cold relay re-invokes once and rejoins hot ok_lbl with 0 deopts!
    ctx.callee_detached  = 1u;
    ctx.force_relay_mode = 0;
    assert(caller_fn(buf_ptr, 20) == 78 && out_box == 78);
    assert(ctx.relay_calls == 1u && ctx.deopt_calls == 0u && ctx.active_spans == 0u);

    // C. Detached/overflowed BOXED return -> routes to boxed_lbl with V16_FAULT_NONE!
    ctx.force_relay_mode = 1;
    assert(caller_fn(buf_ptr, 20) == -555555LL);
    assert(ctx.relay_calls == 2u && ctx.deopt_calls == 1u && ctx.last_fault == V16_FAULT_NONE);
    ctx.active_spans = 0u;

    // D. Callee exception -> routes to exc_lbl with V16_FAULT_CALLEE_EXC!
    ctx.force_relay_mode = 2;
    assert(caller_fn(buf_ptr, 20) == -555555LL);
    assert(
        ctx.relay_calls == 3u && ctx.deopt_calls == 2u && ctx.last_fault == V16_FAULT_CALLEE_EXC
    );

    // E. span_acquire failure (0xBADULL) -> routes to cp0 with V16_FAULT_CALLEE_EXC!
    assert(caller_fn(0xBADULL, 10) == -555555LL);
    assert(ctx.deopt_calls == 3u && ctx.last_fault == V16_FAULT_CALLEE_EXC);

    v16::substrate::release_unit_pin(caller_unit);
    v16::substrate::release_unit_pin(callee_unit);
}

void test_direct_call_three_modes_and_sig_check() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          graph(arena, 1u);
    graph_builder       b(graph);
    b.set_block(0u);
    prim_node param{};
    param.op           = static_cast<uint8_t>(prim_op::constant);
    param.rep          = val_rep::i64;
    param.subop        = static_cast<uint8_t>(const_kind::block_param);
    const uint32_t arg = graph.add_node(param, {0u, 1});
    assert(graph.blocks[0u].params.push(arena, arg));
    const val<any_rep> args[1] = {val<int64_t>{arg}};
    const auto         result  = b.call_direct<int64_t>(0u, args, 0u);
    const val<any_rep> rets[1] = {result};
    b.emit_return(rets);
    direct_callee_desc dc{};
    dc.entry_pc      = 1u;
    dc.arity         = 1u;
    dc.check_sig     = true;
    dc.param_reps[0] = val_rep::f64;
    dc.expected_sig  = compute_sig_key({dc.param_reps, dc.arity});
    dc.ret_reps[0]   = val_rep::i64;
    const lower_env             env{.direct_callees = {&dc, 1u}};
    lower_config                cfg{};
    v16::substrate::MachProgram program{arena};
    const auto                  lowered = lower_prim_to_mach(graph, env, cfg, program);
    assert(!lowered.ok());
    assert(std::string_view(lowered.error) == "DIRECT_CALLEE_SIG_MISMATCH");

    // Compile sum_down(n): n + sum_down(n - 1), with zero as the base case.
    prim_graph    recursive_g(arena, 3u);
    graph_builder rb(recursive_g);
    auto          add_param = [&](uint32_t block, uint16_t index) {
        prim_node pn{};
        pn.op             = static_cast<uint8_t>(prim_op::constant);
        pn.rep            = val_rep::i64;
        pn.subop          = static_cast<uint8_t>(const_kind::block_param);
        pn.aux_id         = block;
        pn.extra_u16      = index;
        const uint32_t id = recursive_g.add_node(pn, {0u, 1});
        assert(recursive_g.blocks[block].params.push(arena, id));
        return val<int64_t>{id};
    };
    rb.set_block(0u);
    const auto n        = add_param(0u, 0u);
    const auto zero     = rb.constant<int64_t>(0);
    const auto positive = rb.compare<int64_t>(cmp_pred::gt, n, zero);
    assert(recursive_g.ensure_block(1u) && recursive_g.ensure_block(2u));
    rb.region_branch(positive, 1u, 2u);
    rb.set_block(1u);
    const auto         one           = rb.constant<int64_t>(1);
    const auto         prev          = rb.binary<int64_t>(binary_kind::sub, n, one);
    const val<any_rep> recur_args[1] = {prev};
    const auto         rec           = rb.call_direct<int64_t>(0u, recur_args, 1u);
    const auto         sum           = rb.binary<int64_t>(binary_kind::add, n, rec);
    const val<any_rep> sum_ret[1]    = {sum};
    rb.emit_return(sum_ret);
    rb.set_block(2u);
    const auto         base        = rb.constant<int64_t>(0);
    const val<any_rep> base_ret[1] = {base};
    rb.emit_return(base_ret);

    direct_callee_desc self_dc{};
    self_dc.arity = 1u;
    self_dc.kind  = direct_callee_kind::self_recurse;
    lower_env    self_env{.direct_callees = {&self_dc, 1u}};
    lower_config status_cfg{};
    status_cfg.abi      = entry_abi::prim_status_out;
    status_cfg.qualname = "direct_call_sum_down";
    lower_result self_lr{};
    auto*        self_unit = compile_prim_unit(
        recursive_g, self_env, status_cfg, v16::substrate::host_arch(), &self_lr
    );
    assert(self_lr.ok() && self_unit != nullptr);
    using status_fn_t     = uint32_t (*)(uint64_t, prim_call_out*);
    auto          self_fn = reinterpret_cast<status_fn_t>(self_unit->entry_ptrs[0]);
    prim_call_out self_out{};
    assert(self_fn(5u, &self_out) == V16_STATUS_OK);
    assert(self_out.rets[0].i64 == 15);

    // Indirect signature-slot call: watcher detachment clears the slot and cold-relays.
    pr90_call_ctx relay_ctx{};
    uint64_t      sig_slot_pc = reinterpret_cast<uint64_t>(self_unit->entry_ptrs[0]);
    prim_graph    relay_g(arena, 1u);
    graph_builder ib(relay_g);
    ib.set_block(0u);
    prim_node ip{};
    ip.op              = static_cast<uint8_t>(prim_op::constant);
    ip.rep             = val_rep::i64;
    ip.subop           = static_cast<uint8_t>(const_kind::block_param);
    const uint32_t iid = relay_g.add_node(ip, {0u, 1});
    assert(relay_g.blocks[0u].params.push(arena, iid));
    const val<int64_t> iv{iid};
    const val<any_rep> iargs[1] = {iv};
    const auto         iresult  = ib.call_direct<int64_t>(0u, iargs, 2u);
    const val<any_rep> iret[1]  = {iresult};
    ib.emit_return(iret);
    direct_callee_desc indirect{};
    indirect.entry_pc      = reinterpret_cast<uint64_t>(&sig_slot_pc);
    indirect.arity         = 1u;
    indirect.kind          = direct_callee_kind::indirect_sig_slot;
    indirect.check_sig     = true;
    indirect.param_reps[0] = val_rep::i64;
    indirect.expected_sig  = compute_sig_key({indirect.param_reps, indirect.arity});
    indirect.ret_reps[0]   = val_rep::i64;
    lower_env indirect_env{};
    indirect_env.direct_callees = {&indirect, 1u};
    indirect_env.direct_call_fn = pr90_direct_relay;
    indirect_env.deopt_ctx      = &relay_ctx;
    lower_result indirect_lr{};
    auto*        indirect_unit = compile_prim_unit(
        relay_g, indirect_env, status_cfg, v16::substrate::host_arch(), &indirect_lr
    );
    assert(indirect_lr.ok() && indirect_unit != nullptr);
    auto          indirect_fn = reinterpret_cast<status_fn_t>(indirect_unit->entry_ptrs[0]);
    prim_call_out indirect_out{};
    assert(indirect_fn(5u, &indirect_out) == V16_STATUS_OK);
    assert(indirect_out.rets[0].i64 == 15 && relay_ctx.relay_calls == 0u);
    sig_slot_pc  = 0ULL;
    indirect_out = {};
    assert(indirect_fn(5u, &indirect_out) == V16_STATUS_OK);
    assert(indirect_out.rets[0].i64 == 6 && relay_ctx.relay_calls == 1u);
    v16::substrate::release_unit_pin(indirect_unit);
    v16::substrate::release_unit_pin(self_unit);
}

struct frame_slot_test_ctx {
    using fn_t  = int64_t (*)(int64_t);
    fn_t     fn = nullptr;
    void*    cs_slots[2]{};
    void*    span_slot = nullptr;
    uint64_t magic[2]{};
    int      level = 0;
};

frame_slot_test_ctx* active_frame_slot_test = nullptr;

void frame_slot_cs_enter(void* slot, uint64_t, uint64_t, uint32_t) {
    auto&      ctx   = *active_frame_slot_test;
    const auto level = static_cast<size_t>(ctx.level);
    assert(level < 2u);
    ctx.cs_slots[level] = slot;
    ctx.magic[level]    = 0xC5A7000000000000ULL | level;
    std::memcpy(slot, &ctx.magic[level], sizeof(uint64_t));
    if (ctx.level == 0) {
        ++ctx.level;
        assert(ctx.fn(1) == 1);
        --ctx.level;
    }
}

void frame_slot_cs_exit(void* slot) {
    uint64_t magic = 0;
    std::memcpy(&magic, slot, sizeof(magic));
    auto&        ctx   = *active_frame_slot_test;
    const size_t level = (slot == ctx.cs_slots[0]) ? 0u : 1u;
    assert(magic == ctx.magic[level]);
}

int32_t frame_slot_span_acquire(void* slot, uint64_t, uint32_t, uint32_t, void*) {
    auto& ctx     = *active_frame_slot_test;
    ctx.span_slot = slot;
    assert(
        slot
        == static_cast<void*>(
            static_cast<std::byte*>(ctx.cs_slots[static_cast<size_t>(ctx.level)]) + 32
        )
    );
    return 0;
}

void frame_slot_span_release(void* slot, void*) {
    assert(slot == active_frame_slot_test->span_slot);
}

void test_frame_owned_host_resource_slots() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          graph(arena, 1u);
    graph_builder       b(graph);
    b.set_block(0u);
    prim_node depth_node{};
    depth_node.op    = static_cast<uint8_t>(prim_op::constant);
    depth_node.rep   = val_rep::i64;
    depth_node.subop = static_cast<uint8_t>(const_kind::block_param);
    const auto depth = graph.add_node(depth_node, {0u, 1});
    assert(graph.blocks[0u].params.push(arena, depth));
    const auto owner = b.constant<obj_ref>(obj_ref{reinterpret_cast<uintptr_t>(&graph)});
    const auto token = b.critical_enter(owner, {}, 0u);
    b.critical_exit(token);
    const auto span = b.span_acquire(owner, 0u, 0u, 0u);
    b.span_release(span);
    const val<any_rep> ret[1] = {val<any_rep>{depth}};
    b.emit_return(ret);
    assert(verify_graph(graph).ok());

    frame_slot_test_ctx ctx{};
    active_frame_slot_test = &ctx;
    lower_env env{};
    env.cs_slot_bytes        = 32u;
    env.span_slot_bytes      = 128u;
    env.cs_enter_slot_fn     = frame_slot_cs_enter;
    env.cs_exit_slot_fn      = frame_slot_cs_exit;
    env.span_acquire_slot_fn = frame_slot_span_acquire;
    env.span_release_slot_fn = frame_slot_span_release;
    lower_config cfg{};
    cfg.abi      = entry_abi::c_scalar;
    cfg.qualname = "frame_owned_host_resource_slots";
    lower_result result{};
    auto*        unit = compile_prim_unit(graph, env, cfg, v16::substrate::host_arch(), &result);
    assert(result.ok() && unit != nullptr);
    ctx.fn = reinterpret_cast<frame_slot_test_ctx::fn_t>(unit->entry_ptrs[0]);
    assert(ctx.fn(0) == 0);
    assert(ctx.cs_slots[0] != nullptr && ctx.cs_slots[1] != nullptr);
    const auto distance = (ctx.cs_slots[0] > ctx.cs_slots[1]) ?
                              (reinterpret_cast<uintptr_t>(ctx.cs_slots[0])
                               - reinterpret_cast<uintptr_t>(ctx.cs_slots[1])) :
                              (reinterpret_cast<uintptr_t>(ctx.cs_slots[1])
                               - reinterpret_cast<uintptr_t>(ctx.cs_slots[0]));
    assert(distance >= 160u);
    assert(ctx.span_slot != nullptr);
    v16::substrate::release_unit_pin(unit);
    active_frame_slot_test = nullptr;
}

struct live_deopt_test_ctx {
    void*    slot  = nullptr;
    uint32_t exits = 0;
};

live_deopt_test_ctx* active_live_deopt_test = nullptr;

void live_deopt_cs_enter(void* slot, uint64_t, uint64_t, uint32_t) {
    active_live_deopt_test->slot = slot;
    constexpr uint64_t magic     = 0xD30F7A6E5A11ULL;
    std::memcpy(slot, &magic, sizeof(magic));
}

void live_deopt_cs_exit(void* slot) {
    uint64_t value = 1;
    std::memcpy(&value, slot, sizeof(value));
    assert(value == 0 || value == 0xD30F7A6E5A11ULL);
    ++active_live_deopt_test->exits;
}

uint32_t live_deopt_spill(const v16::substrate::deopt_spill_frame* frame, void*) {
    assert(frame != nullptr && frame->host_res_base != nullptr);
    assert(frame->call_out != nullptr);
    uint64_t magic = 0;
    std::memcpy(&magic, frame->host_res_base, sizeof(magic));
    assert(magic == 0xD30F7A6E5A11ULL);
    std::memset(frame->host_res_base, 0, 32);
    live_deopt_cs_exit(frame->host_res_base);
    auto* out        = static_cast<prim_call_out*>(frame->call_out);
    out->status      = V16_STATUS_BOXED;
    out->rets[0].i64 = 919;
    return V16_STATUS_BOXED;
}

void test_lower_live_frame_deopt_spill_cb() {
    dct8::lexical_scope scope;
    compile_arena       arena(scope);
    prim_graph          graph(arena, 1u);
    slot_ssa_builder    ssa(graph, 1u);
    graph_builder&      b = ssa.emit();
    b.set_block(0u);
    const val<int64_t> flag{ssa.bind_entry_param(0u, val_rep::i64).id};
    const auto         owner = b.constant<obj_ref>(obj_ref{reinterpret_cast<uintptr_t>(&graph)});
    const auto         token = b.critical_enter(owner, {}, 0u);
    const auto    ok_cond    = b.compare(cmp_pred::ne, val<int64_t>{flag}, b.constant<int64_t>(0));
    cutpoint_desc cp0{};
    cp0.cutpoint_id    = 0u;
    cp0.active_cs_mask = 1u;
    assert(graph.cutpoints.push_back(cp0));
    b.guard_pred(ok_cond, 0u);
    b.critical_exit(token);
    const val<any_rep> ret[1] = {val<any_rep>{b.constant<int64_t>(0).id}};
    b.emit_return(ret);
    assert(ssa.finalize());
    assert(verify_graph(graph).ok());

    live_deopt_test_ctx ctx{};
    active_live_deopt_test = &ctx;
    lower_env env{};
    env.cs_slot_bytes        = 32u;
    env.cs_enter_slot_fn     = live_deopt_cs_enter;
    env.cs_exit_slot_fn      = live_deopt_cs_exit;
    env.on_deopt_spill_frame = live_deopt_spill;
    lower_config cfg{};
    cfg.abi      = entry_abi::prim_status_out;
    cfg.qualname = "lower_live_frame_deopt_spill_cb";
    lower_result lres{};
    auto*        unit = compile_prim_unit(graph, env, cfg, v16::substrate::host_arch(), &lres);
    assert(lres.ok() && unit != nullptr);
    using fn_t = uint32_t (*)(uint64_t, prim_call_out*);
    prim_call_out out{};
    auto          status = reinterpret_cast<fn_t>(unit->entry_ptrs[0])(0u, &out);
    assert(status == V16_STATUS_BOXED);
    assert(out.status == V16_STATUS_BOXED);
    assert(out.rets[0].i64 == 919);
    assert(ctx.exits == 1u);
    out    = {};
    status = reinterpret_cast<fn_t>(unit->entry_ptrs[0])(1u, &out);
    assert(status == V16_STATUS_OK);
    assert(out.status == V16_STATUS_OK);
    assert(ctx.exits == 2u);
    v16::substrate::release_unit_pin(unit);
    active_live_deopt_test = nullptr;
}

void test_fail_closed_hooks_and_guards_in_loop() {
    using namespace v16::prim;
    // 1. safepoint_poll without eval_breaker_addr fails closed.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const auto x = ssa.bind_entry_param(0u, val_rep::i64);
        ssa.emit().safepoint_poll(0u);
        const val<any_rep> ret[1] = {x};
        ssa.emit_return(ret);
        assert(ssa.finalize());
        lower_env    env{};
        lower_config cfg{};
        cfg.run_verifier = false;
        lower_result lr{};
        assert(compile_prim_unit(g, env, cfg, v16::substrate::host_arch(), &lr) == nullptr);
        assert(!lr.ok() && std::string_view(lr.error) == "MISSING_EVAL_BREAKER");
    }
    // 2. critical_enter / critical_exit without hooks fail closed.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const auto obj = ssa.bind_entry_param(0u, val_rep::obj_ref);
        const auto tok = ssa.emit().critical_enter({obj.id}, {}, 0u);
        ssa.emit().critical_exit(tok);
        const val<any_rep> ret[1] = {obj};
        ssa.emit_return(ret);
        assert(ssa.finalize());
        lower_env    env{};
        lower_config cfg{};
        cfg.run_verifier = false;
        lower_result lr{};
        assert(compile_prim_unit(g, env, cfg, v16::substrate::host_arch(), &lr) == nullptr);
        assert(!lr.ok() && std::string_view(lr.error) == "MISSING_CS_HOOK");
    }
    // 3. guards_in_loop counts surviving guards inside backedge-reachable loops.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 1u);
        slot_ssa_builder    ssa(g, 1u);
        ssa.begin_block(0u);
        const auto n = ssa.bind_entry_param(0u, val_rep::i64);
        ssa.emit_jump(1u);
        ssa.begin_block(1u);
        const auto zero = ssa.emit().constant<int64_t>(0);
        const auto pos  = ssa.emit().compare<int64_t>(cmp_pred::gt, {n.id}, zero);
        ssa.emit().guard_pred(pos, 0u);
        ssa.emit_branch(pos, 1u, 2u);
        ssa.begin_block(2u);
        const val<any_rep> ret[1] = {n};
        ssa.emit_return(ret);
        assert(ssa.finalize());
        compile_metrics m{};
        assert(simplify_graph(g, &m));
        assert(m.guards_in_loop == 1u);
    }
    // 4. Single-pred chain into sealed multi-pred loop header must not hit spurious K_ACTIVE.
    {
        dct8::lexical_scope scope;
        compile_arena       arena(scope);
        prim_graph          g(arena, 2u);
        slot_ssa_builder    ssa(g, 2u);
        ssa.begin_block(0u);
        const auto zero = ssa.emit().constant<int64_t>(0);
        const auto one  = ssa.emit().constant<int64_t>(1);
        const auto n    = ssa.bind_entry_param(0u, val_rep::i64);
        ssa.write_local(0u, 1u, zero);   // s = 0
        ssa.emit_jump(1u);
        ssa.begin_block(1u);   // header (sealed after backedges)
        const auto i_val = ssa.read_local(1u, 0u, val_rep::i64);
        const auto cont  = ssa.emit().compare<int64_t>(cmp_pred::lt, {i_val.id}, {n.id});
        ssa.emit_branch(cont, 2u, 4u);
        ssa.begin_block(2u);   // single-pred body -> branch to continue (1) or add (3)
        ssa.seal_block(2u);
        const auto is_even = ssa.emit().compare<int64_t>(
            cmp_pred::eq,
            ssa.emit().binary<int64_t>(binary_kind::bit_and, {i_val.id}, one),
            zero
        );
        ssa.emit_branch(is_even, 3u, 1u);
        ssa.begin_block(3u);   // add branch reads s through bb2 -> bb1 while bb1 seals
        ssa.seal_block(3u);
        const auto s_cur = ssa.read_local(3u, 1u, val_rep::i64);
        const auto s_nxt = ssa.emit().binary<int64_t>(binary_kind::add, {s_cur.id}, {i_val.id});
        ssa.write_local(3u, 1u, s_nxt);
        ssa.emit_jump(1u);
        ssa.begin_block(4u);
        const auto         s_out  = ssa.read_local(4u, 1u, val_rep::i64);
        const val<any_rep> ret[1] = {s_out};
        ssa.emit_return(ret);
        assert(ssa.finalize());
        for (const auto& nd : g.nodes)
            assert(!(prim_op(nd.op) == prim_op::constant
                     && const_kind(nd.subop) == const_kind::unbound));
    }
}

}   // namespace

int main() {
    test_fail_closed_hooks_and_guards_in_loop();
    test_freeze_prim_graph_single_slab_zero_copy();
    test_layouts_and_op_table();
    test_all_32_primitives_and_ieee_const_dedup();
    test_diamond_join_and_trivial_pruning();
    test_nested_unsealed_loops_and_cascade_pruning();
    test_local_events_defer_release_and_eval_stack();
    test_mixed_rep_join_coerces_scalar_edge();
    test_varint_slot_map_and_immutable_clone();
    test_simplify_ieee754_ovf_gvn_and_licm();
    test_sroa_virtual_aggregate_alias_and_elision();
    test_sroa_critical_section_elision();
    test_ownership_join_aliasing_store_and_multi_return();
    test_verify_graph_negative_controls();
    test_resume_boxed_lifo_cs_span_guard_and_swap_loop();
    test_cs_out_of_order_lifo_and_ft_suspend();
    test_resume_boxed_exc_range_and_callee_exc();
    test_lower_prim_native_loop_ovf_deopt_to_resume_boxed();
    test_lower_prim_unbox_2limb_rc_pmost_and_status_out_tuple();
    test_lower_prim_callee_exc_and_cross_isa_x86_64();
    test_fix2_ownership_and_ssa_builder_regressions();
    test_fix3_recovery_stepping_lifo_and_spill_validator();
    test_pr87_trampoline_spills_region_branch_and_invalid_vreg();
    test_pr88_projection_sroa_verify_and_resume_boxed();
    test_pr90_4status_direct_calls_spans_and_mem_barriers();
    test_direct_call_three_modes_and_sig_check();
    test_frame_owned_host_resource_slots();
    test_lower_live_frame_deopt_spill_cb();
    std::puts("prim_ir_unit_tests: ALL PASSED");
    return 0;
}
