// SPDX-License-Identifier: MIT
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <dct8/lexical_arena.hpp>

#include "substrate/substrate.hpp"

namespace {

using namespace v16::prim;
using v16::substrate::compile_arena;

void test_layouts_and_op_table() {
    static_assert(sizeof(prim_node) == 16);
    static_assert(alignof(prim_node) == 16);
    static_assert(sizeof(rep_pair) == 8);
    static_assert(sizeof(local_event) == 20);
    static_assert(PRIM_OP_COUNT == 32u);

    uint32_t term_mask = 0u;
    for (uint8_t code = 0; code < PRIM_OP_COUNT; code += 1u) {
        const auto op = static_cast<prim_op>(code);
        const char* name = prim_op_name(op);
        assert(name != nullptr && name[0] != '\0');
        assert(std::strcmp(name, "invalid_prim_op") != 0);
        if (is_terminator_op(op)) {
            term_mask |= (1u << code);
        }
    }
    const uint32_t expected_terms =
        (1u << static_cast<uint8_t>(prim_op::region_branch)) |
        (1u << static_cast<uint8_t>(prim_op::region_jump)) |
        (1u << static_cast<uint8_t>(prim_op::deopt_continue));
    assert(term_mask == expected_terms);

    size_t visited_bytes = 0;
    const val_rep scalar_reps[11] = {
        val_rep::bool_, val_rep::i8,  val_rep::u8,  val_rep::i16,
        val_rep::u16,   val_rep::i32, val_rep::u32, val_rep::i64,
        val_rep::u64,   val_rep::f32, val_rep::f64,
    };
    for (val_rep r : scalar_reps) {
        assert(is_scalar_rep(r));
        visited_bytes += visit_scalar_rep(r, []<typename T>(std::type_identity<T>) {
            return sizeof(T);
        });
    }
    assert(visited_bytes == (1u + 1u + 1u + 2u + 2u + 4u + 4u + 8u + 8u + 4u + 8u));
    assert(!is_scalar_rep(val_rep::void_));
    assert(!is_scalar_rep(val_rep::obj_ref));
}

void test_all_32_primitives_and_ieee_const_dedup() {
    dct8::lexical_scope scope;
    compile_arena arena(scope);
    prim_graph g(arena, 4u);
    graph_builder b(g);
    b.set_block(0u);
    b.set_loc(12u, 42);

    // IEEE-754 +0.0 and -0.0 must NOT collide in const pool; identical values must dedup.
    const auto pos_zero1 = b.constant<double>(0.0);
    const auto pos_zero2 = b.constant<double>(0.0);
    const auto neg_zero  = b.constant<double>(-0.0);
    assert(g.nodes[pos_zero1.id].lhs == g.nodes[pos_zero2.id].lhs);
    assert(g.nodes[pos_zero1.id].lhs != g.nodes[neg_zero.id].lhs);

    const uint64_t limbs[8] = {7ULL, 0, 0, 0, 0, 0, 0, 0};
    const auto acc_c = b.constant_exact(limbs);
    assert(g.nodes[acc_c.id].rep == val_rep::exact_acc);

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

    const auto fval = b.cast<double, int64_t>(cast_kind::int_to_float_ieee, sel);
    const auto boxed = b.box<double>(fval);
    const auto unboxed = b.unbox<double>(boxed, 4u);
    assert(g.rep_pairs.size() == 1u);
    assert(g.rep_pairs[0].boxed_id == boxed.id);
    assert(g.rep_pairs[0].unboxed_id == unboxed.id);

    b.depend_watch(99u);
    b.guard_pred(cmp, 5u);
    b.guard_epoch(boxed, 2u, 77u, 6u);

    const auto cs = b.critical_enter(boxed, {}, 0u);
    const auto fld = b.load_field<obj_ref>(boxed, 1u, mem_order::volatile_locked, cs);
    b.store_field<obj_ref>(boxed, 1u, fld, mem_order::volatile_locked, cs);
    const auto elem = b.load_indexed<obj_ref>(boxed, c3, 2u, mem_order::volatile_locked, cs);
    b.store_indexed<obj_ref>(boxed, c3, 2u, elem, mem_order::volatile_locked, cs);
    b.critical_exit(cs);

    const val<any_rep> vslots[2] = {boxed, elem};
    const auto vobj = b.alloc_virt(3u, vslots);
    const auto mat  = b.commit_virt(vobj, 4u, vslots);
    const auto retd = b.retain_ref(mat);
    const auto pin  = b.borrow_pin(retd, boxed);
    b.release_ref(pin);

    const auto dcall = b.call_direct<int64_t>(11u, vslots, 7u);
    const val<any_rep> cargs[1] = {dcall};
    const auto pcall = b.call_frame_pure<double>(0xDEADBEEFULL, pure_call_eff::pure_total, cargs);
    b.safepoint_poll(8u);

    const auto sp = b.span_acquire(boxed, 0u, 8u, 9u);
    const val<any_rep> sins[1] = {sp};
    const auto sk = b.stream_kernel<double>(1u, sins, sp);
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
    compile_arena arena(scope);
    prim_graph g(arena, 3u);
    slot_ssa_builder ssa(g, 3u);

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
        binary_kind::add, val<int64_t>{x_join.id}, val<int64_t>{y_join.id});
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
    compile_arena arena(scope);
    prim_graph g(arena, 3u);
    slot_ssa_builder ssa(g, 3u);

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
        binary_kind::add, val<int64_t>{j_hdr.id}, val<int64_t>{inv_read.id});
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
    const auto j_out = ssa.read_local(4u, 1u, val_rep::i64);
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
    compile_arena arena(scope);
    prim_graph g(arena, 4u);
    slot_ssa_builder ssa(g, 4u);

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
    const auto fresh_obj =
        ssa.emit().constant<obj_ref>(obj_ref{0x12340ULL}, borrow_kind::pinned_const);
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
    compile_arena arena(scope);
    prim_graph g(arena, 2u);
    slot_ssa_builder ssa(g, 2u);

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
    const auto merged = ssa.read_local(3u, 1u, val_rep::obj_ref);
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
    compile_arena arena(scope);
    prim_graph src(arena, 2u);
    graph_builder b(src);
    b.set_block(0u);
    const auto c1 = b.constant<int64_t>(21);
    const auto c2 = b.constant<int64_t>(21);
    const auto s  = b.binary<int64_t>(binary_kind::add, c1, c2);
    const val<any_rep> ret[1] = {s};
    b.emit_return(ret);

    const slot_binding bindings[2] = {
        {20000u, 3u, val_rep::i64},
        {s.id, 15u, val_rep::obj_ref},
    };
    const uint32_t off = encode_slot_map(src, bindings);
    slot_binding decoded[2]{};
    assert(decode_slot_map(
        {src.slot_map_bytes.data(), src.slot_map_bytes.size()}, off, 2u, decoded));
    assert(decoded[0].ssa_val_id == 20000u && decoded[0].slot_idx == 3u);
    assert(decoded[1].ssa_val_id == s.id && decoded[1].rep == val_rep::obj_ref);

    const size_t orig_inst_cnt = src.blocks[0u].insts.size;
    prim_graph* opt = clone_opt_graph(src);
    assert(opt != nullptr);
    compile_metrics m{};
    assert(simplify_graph(*opt, &m));
    // Source resume_graph must stay untouched while opt_graph folds 21 + 21 -> 42.
    assert(src.blocks[0u].insts.size == orig_inst_cnt);
    assert(opt->blocks[0u].insts.size < orig_inst_cnt);
}

void test_simplify_ieee754_ovf_gvn_and_licm() {
    dct8::lexical_scope scope;
    compile_arena arena(scope);
    prim_graph g(arena, 3u);
    slot_ssa_builder ssa(g, 3u);

    ssa.begin_block(0u);
    const auto p_int = ssa.bind_entry_param(0u, val_rep::i64);
    const auto p_flt = ssa.bind_entry_param(1u, val_rep::f64);
    const auto p_obj = ssa.bind_entry_param(2u, val_rep::obj_ref);

    // Python floor division -7 // 2 == -4 folds; INT64_MIN // -1 and x // 0 must NOT fold!
    const auto m7 = ssa.emit().constant<int64_t>(-7);
    const auto c2 = ssa.emit().constant<int64_t>(2);
    const auto q_ok = ssa.emit().divmod_floor<int64_t>(divmod_kind::floor_div, m7, c2, 1u);
    const auto imin = ssa.emit().constant<int64_t>(INT64_MIN);
    const auto m1   = ssa.emit().constant<int64_t>(-1);
    const auto q_ov = ssa.emit().divmod_floor<int64_t>(divmod_kind::floor_div, imin, m1, 2u);

    // IEEE-754: p_flt + 0.0 and p_flt == p_flt must NOT fold; p_int + 0 and unbox(box(p_flt)) DO!
    const auto fz   = ssa.emit().constant<double>(0.0);
    const auto fadd = ssa.emit().binary<double>(
        binary_kind::add, val<double>{p_flt.id}, fz);
    const auto feq  = ssa.emit().compare<double>(
        cmp_pred::eq, val<double>{p_flt.id}, val<double>{p_flt.id});
    const auto iz   = ssa.emit().constant<int64_t>(0);
    const auto iadd = ssa.emit().binary<int64_t>(
        binary_kind::add, val<int64_t>{p_int.id}, iz, ovf_policy::deopt_on_ovf, 3u);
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
    compile_arena arena(scope);
    prim_graph g(arena, 0u);
    graph_builder b(g);
    b.set_block(0u);

    const auto x0 = b.constant<int64_t>(10);
    const auto y0 = b.constant<int64_t>(20);
    const val<any_rep> init_fields[2] = {x0, y0};
    const auto pt = b.alloc_virt(1u, init_fields);
    const auto alias = b.borrow_pin(pt);
    const auto x1 = b.constant<int64_t>(99);
    b.store_field<int64_t>(alias, 0u, x1);
    const auto rx = b.load_field<int64_t>(pt, 0u);
    const auto ry = b.load_field<int64_t>(pt, 1u);
    const auto sum = b.binary<int64_t>(binary_kind::add, rx, ry);
    const val<any_rep> ret[1] = {sum};
    b.emit_return(ret);

    compile_metrics m{};
    assert(sroa_containers(g, &m));
    assert(m.virt_allocs_elided == 1u);
    assert(m.virt_commits_emitted == 0u);
    assert(g.nodes[sum.id].lhs == x1.id);
    assert(g.nodes[sum.id].rhs == y0.id);
}

void test_ownership_join_aliasing_store_and_multi_return() {
    dct8::lexical_scope scope;
    compile_arena arena(scope);
    prim_graph g(arena, 4u);
    slot_ssa_builder ssa(g, 4u);

    // Mirrors ownership_example.py:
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
    const auto elem = ssa.emit().load_indexed<obj_ref>(
        left, idx0, 1u, mem_order::volatile_locked, cs1);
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
        right, idx0, 1u, val<obj_ref>{repl.id}, mem_order::volatile_locked, cs3);
    // Mark pre-checked atomic-leaf slot overwrite per Theorem 2.
    g.nodes[g.blocks[3u].insts.data[g.blocks[3u].insts.size - 1u]].policy |=
        MEM_PROVEN_ATOMIC_LEAF;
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
    const auto bb1_ops = g.blocks[1u].insts.span();
    uint32_t ret_pos = UINT32_MAX;
    uint32_t exit_pos = UINT32_MAX;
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
        compile_arena arena(scope);
        prim_graph g(arena, 2u);
        slot_ssa_builder ssa(g, 2u);
        ssa.begin_block(0u);
        const auto obj = ssa.bind_entry_param(0u, val_rep::obj_ref);
        const auto unk = ssa.bind_entry_param(1u, val_rep::obj_ref);
        const auto v1  = ssa.emit().constant<int64_t>(5);
        ssa.emit().store_field<int64_t>(val<obj_ref>{obj.id}, 0u, v1);
        ssa.emit().release_ref(val<obj_ref>{unk.id});
        ssa.emit_return();
        assert(ssa.finalize());
        assert(verify_graph(g).err == verify_err::post_effect_may_run_py);
    }
    // 2. Non-monotone post-effect cutpoint & split DEFER_RELEASE -> exit_coords_non_monotone.
    {
        dct8::lexical_scope scope;
        compile_arena arena(scope);
        prim_graph g(arena, 2u);
        slot_ssa_builder ssa(g, 2u);
        ssa.begin_block(0u);
        const auto obj = ssa.bind_entry_param(0u, val_rep::obj_ref);
        ssa.write_local(0u, 1u, obj, LOCAL_EV_DEFER_RELEASE);
        const auto ld = ssa.read_local(0u, 1u, val_rep::obj_ref);
        cutpoint_desc cp{};
        cp.cutpoint_id = 0u;
        cp.resume_prim_pc = ld.id;
        cp.resume_ev_idx = 1u; // Splits store(DEFER_RELEASE) at ev 0 and load at ev 1!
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
        compile_arena arena(scope);
        prim_graph g(arena, 1u);
        slot_ssa_builder ssa(g, 1u);
        ssa.begin_block(0u);
        const auto maybe_null = ssa.load_and_clear_local(0u, 0u);
        const auto bad = ssa.emit().unbox<int64_t>(maybe_null, 0u);
        const val<any_rep> ret[1] = {bad};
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

int mock_host_prim(void* ctx,
                   uint32_t node_id,
                   const prim_node& n,
                   std::span<const uint32_t>,
                   val_slot* ssa_vals,
                   step_cursor*) {
    auto* st = static_cast<mock_host_state*>(ctx);
    if (static_cast<prim_op>(n.op) == prim_op::call_direct) {
        st->callee_runs += 1u;
        return -1;
    }
    ssa_vals[node_id].u64 = 777ULL;
    return 0;
}

int mock_unhandled(void* ctx, uint32_t bc_off) {
    auto* st = static_cast<mock_host_state*>(ctx);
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
    compile_arena arena(scope);
    prim_graph g(arena, 0u);
    graph_builder b(g);

    // bb0: span_release(sp0), then jump to single-line swap loop bb1(a=10, b=20, k=3).
    b.set_block(0u);
    b.set_loc(0u, 50);
    const auto dummy_owner = b.constant<obj_ref>(obj_ref{0x900ULL}, borrow_kind::pinned_const);
    const auto sp0 = b.span_acquire(dummy_owner, 0u, 8u, 0u);
    const auto vobj = b.alloc_virt(1u, {});
    const auto v_alias = b.borrow_pin(vobj);
    const auto same_id = b.compare<obj_ref>(cmp_pred::eq, vobj, v_alias);
    b.guard_pred(same_id, 0u);
    b.span_release(sp0);
    const auto a0 = b.constant<int64_t>(10);
    const auto b0 = b.constant<int64_t>(20);
    const auto k0 = b.constant<int64_t>(3);
    const val<any_rep> init_args[3] = {a0, b0, k0};
    b.region_jump(1u, init_args);

    // bb1: single-line loop (line 60) swapping (a, b) = (b, a) for k trips!
    assert(g.ensure_block(1u));
    auto mk_p = [&](uint16_t idx) -> val<int64_t> {
        prim_node pn{};
        pn.op = static_cast<uint8_t>(prim_op::constant);
        pn.rep = val_rep::i64;
        pn.subop = static_cast<uint8_t>(const_kind::block_param);
        pn.aux_id = 1u;
        pn.extra_u16 = idx;
        const uint32_t id = g.add_node(pn, {4u, 60});
        (void)g.blocks[1u].params.push(arena, id);
        return {id};
    };
    const auto pa = mk_p(0u);
    const auto pb = mk_p(1u);
    const auto pk = mk_p(2u);

    b.set_block(1u);
    b.set_loc(4u, 60);
    const auto zero = b.constant<int64_t>(0);
    const auto one  = b.constant<int64_t>(1);
    const auto kn   = b.binary<int64_t>(binary_kind::sub, pk, one);
    const auto more = b.compare<int64_t>(cmp_pred::gt, kn, zero);
    const val<any_rep> back_args[3] = {pb, pa, kn};
    const val<any_rep> exit_args[1] = {pb};
    assert(g.ensure_block(2u));
    prim_node p_out_n{};
    p_out_n.op = static_cast<uint8_t>(prim_op::constant);
    p_out_n.rep = val_rep::i64;
    p_out_n.subop = static_cast<uint8_t>(const_kind::block_param);
    p_out_n.aux_id = 2u;
    const uint32_t p_out = g.add_node(p_out_n, {12u, 61});
    (void)g.blocks[2u].params.push(arena, p_out);
    b.region_branch(more, 1u, 2u, back_args, exit_args);

    b.set_block(2u);
    b.set_loc(12u, 61);
    const val<any_rep> rvals[1] = {val<any_rep>{p_out}};
    b.emit_return(rvals);

    // Resume right at guard_pred(same_id) (after span_acquire & alloc_virt ran natively).
    const slot_binding sb[1] = {{sp0.id, 0u, val_rep::span_view}};
    const uint32_t sm_off = encode_slot_map(g, sb);
    const virt_obj_plan vp[2] = {{0u, 1u, 0u, 0u}, {0u, 1u, 0u, 0u}};
    cutpoint_desc cp{};
    cp.cutpoint_id = 0u;
    cp.resume_prim_pc = same_id.id;
    cp.active_cs_mask = (1u << 1u) | (1u << 4u);
    cp.active_span_mask = (1u << 0u) | (1u << 2u);
    cp.slot_map_offset = sm_off;
    cp.slot_count = 1u;
    cp.virt_obj_count = 2u;
    cp.virt_plans = vp;

    step_cursor cur{};
    cur.slots[0].u64 = 0ULL; // sp0 holds stream slot 0

    mock_host_state st{};
    resume_host host{};
    host.ctx = &st;
    host.on_unlock_cs = mock_unlock_cs;
    host.on_release_span = mock_release_span;
    host.on_materialize_virt = mock_mat_virt;
    host.on_host_prim = mock_host_prim;
    host.on_unhandled_exc = mock_unhandled;

    step_observer obs{};
    obs.ctx = &st;
    obs.granularity = V16_STEP_LINE_CHANGE;
    obs.on_step = mock_step_obs;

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

void test_resume_boxed_exc_range_and_callee_exc() {
    dct8::lexical_scope scope;
    compile_arena arena(scope);
    prim_graph g(arena, 1u);
    slot_ssa_builder ssa(g, 1u);

    // bb0 (bc 10..20): call_direct at bc 14 covered by exc_range [10, 20) -> handler bb1!
    ssa.begin_block(0u);
    ssa.set_loc(14u, 70);
    const auto call_res = ssa.emit().call_direct<int64_t>(0u, {}, 0u);
    const val<any_rep> r0[1] = {call_res};
    ssa.emit_return(r0);

    // Handler bb1 returns recovery sentinel 999.
    ssa.begin_block(1u);
    ssa.seal_block(1u);
    ssa.set_loc(24u, 72);
    const auto rec = ssa.emit().constant<int64_t>(999);
    const val<any_rep> r1[1] = {rec};
    ssa.emit_return(r1);
    assert(ssa.finalize());

    exc_range er{};
    er.start_bc_offset = 10u;
    er.end_bc_offset = 20u;
    er.handler_bb_id = 1u;
    (void)g.exc_ranges.push_back(er);

    cutpoint_desc cp{};
    cp.resume_prim_pc = call_res.id;
    cp.bc_offset = 14u;
    cp.active_span_mask = (1u << 1u);

    step_cursor cur{};
    cur.fault_kind = V16_FAULT_CALLEE_EXC;

    mock_host_state st{};
    resume_host host{};
    host.ctx = &st;
    host.on_release_span = mock_release_span;
    host.on_host_prim = mock_host_prim;

    const resume_result rr = resume_boxed(g, cur, cp, host, nullptr);
    assert(rr.status == resume_status::returned && rr.obj_ref == 999ULL);
    // Callee MUST NOT be re-invoked on V16_FAULT_CALLEE_EXC!
    assert(st.callee_runs == 0u);
    assert(st.span_rel_cnt[1] == 1u);
}

} // namespace

int main() {
    test_layouts_and_op_table();
    test_all_32_primitives_and_ieee_const_dedup();
    test_diamond_join_and_trivial_pruning();
    test_nested_unsealed_loops_and_cascade_pruning();
    test_local_events_defer_release_and_eval_stack();
    test_mixed_rep_join_coerces_scalar_edge();
    test_varint_slot_map_and_immutable_clone();
    test_simplify_ieee754_ovf_gvn_and_licm();
    test_sroa_virtual_aggregate_alias_and_elision();
    test_ownership_join_aliasing_store_and_multi_return();
    test_verify_graph_negative_controls();
    test_resume_boxed_lifo_cs_span_guard_and_swap_loop();
    test_resume_boxed_exc_range_and_callee_exc();
    std::puts("prim_ir_unit_tests: ALL PASSED");
    return 0;
}
