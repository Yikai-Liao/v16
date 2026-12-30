// SPDX-License-Identifier: MIT
//! Nested-loop verification tests for `v16_ir::guards_in_loops`.

use v16_ir::{CmpPred, PrimGraph, Terminator, guards_in_loops, verify_graph};

#[test]
fn guards_in_loops_counts_outer_guard_before_inner_loop() {
    let mut g = PrimGraph::new_i64(1);
    let (e, n) = (g.entry, g.param(g.entry, 0));
    let z = g.const_i64(e, 0);
    let (h_out, guard_bb, deopt_bb, h_in, in_body, out_latch, exit) = (
        g.add_block(),
        g.add_block(),
        g.add_block(),
        g.add_block(),
        g.add_block(), // smaller BlockId than out_latch so inner backedge is processed first
        g.add_block(),
        g.add_block(),
    );
    g.set_term(
        e,
        Terminator::Jump {
            target: h_out,
            args: vec![],
        },
    );
    let c_out = g.compare(h_out, CmpPred::Lt, z, n);
    g.set_term(
        h_out,
        Terminator::BranchIf {
            cond: c_out,
            then_bb: guard_bb,
            then_args: vec![],
            else_bb: exit,
            else_args: vec![],
        },
    );
    let c_guard = g.compare(guard_bb, CmpPred::Ne, n, z);
    g.set_term(
        guard_bb,
        Terminator::BranchIf {
            cond: c_guard,
            then_bb: h_in,
            then_args: vec![],
            else_bb: deopt_bb,
            else_args: vec![],
        },
    );
    g.set_term(deopt_bb, Terminator::Deopt { reason: 1 });
    let c_in = g.compare(h_in, CmpPred::Lt, z, n);
    g.set_term(
        h_in,
        Terminator::BranchIf {
            cond: c_in,
            then_bb: in_body,
            then_args: vec![],
            else_bb: out_latch,
            else_args: vec![],
        },
    );
    g.set_term(
        in_body,
        Terminator::Jump {
            target: h_in,
            args: vec![],
        },
    );
    g.set_term(
        out_latch,
        Terminator::Jump {
            target: h_out,
            args: vec![],
        },
    );
    g.set_term(exit, Terminator::Return(n));

    assert_eq!(verify_graph(&g), Ok(()));
    assert_eq!(guards_in_loops(&g), 1);
}
