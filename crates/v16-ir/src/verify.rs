// SPDX-License-Identifier: MIT
//! Cooper-Harvey-Kennedy dominance, SSA uniqueness, and algebraic type verification.

use std::collections::{BTreeMap, BTreeSet};

use cranelift_entity::EntityRef;

use crate::algebra::{BinaryOp, UnaryOp};
use crate::graph::{PrimGraph, Terminator};
use crate::op::PrimOp;
use crate::rep::{BlockId, InstId, ValType, ValueId};

/// Structural or typing invariant violation reported by [`verify_graph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyErr {
    Empty,
    BadEntry,
    EntryHasPreds,
    BadBlock(BlockId),
    BadInst(InstId),
    DuplicateInst(InstId),
    BadParam { inst: InstId, index: u16 },
    BadValue(ValueId),
    DuplicateDef(ValueId),
    BadOp(&'static str),
    TypeMismatch { expected: ValType, got: ValType },
    ArityMismatch { from: BlockId, to: BlockId },
    NotDominated { use_bb: BlockId, val: ValueId },
    UnreachableBlock(BlockId),
    ReturnTypeMismatch,
}

/// Verify CFG structure, block-param arity/types, SSA uniqueness, dominance, and algebra types.
pub fn verify_graph(graph: &PrimGraph) -> Result<(), VerifyErr> {
    let nb = graph.blocks.len();
    if nb == 0 {
        return Err(VerifyErr::Empty);
    }
    if graph.entry.index() >= nb || !graph.blocks[graph.entry].params.is_empty() {
        return Err(VerifyErr::BadEntry);
    }
    let mut preds = vec![Vec::new(); nb];
    let mut seen_inst = BTreeSet::new();
    let mut def_site = BTreeMap::<ValueId, (BlockId, usize)>::new();
    #[derive(PartialEq, Eq)]
    enum RetSig {
        Scalar(ValType),
        Tuple(Vec<ValType>),
    }
    let mut ret_ty: Option<RetSig> = None;

    let ty_of = |v: ValueId| {
        graph
            .value_types
            .get(v)
            .copied()
            .ok_or(VerifyErr::BadValue(v))
    };
    let chk_val = |v: ValueId, expected: ValType| -> Result<(), VerifyErr> {
        let got = ty_of(v)?;
        if got != expected {
            return Err(VerifyErr::TypeMismatch { expected, got });
        }
        Ok(())
    };
    let mut record_def = |v: ValueId, ty: ValType, bb: BlockId, pos: usize| {
        chk_val(v, ty)?;
        if def_site.insert(v, (bb, pos)).is_some() {
            return Err(VerifyErr::DuplicateDef(v));
        }
        Ok(())
    };
    let mut chk_ret = |sig: RetSig| {
        if ret_ty.as_ref().is_some_and(|prev| prev != &sig) {
            return Err(VerifyErr::ReturnTypeMismatch);
        }
        ret_ty = Some(sig);
        Ok(())
    };

    for (bb, blk) in graph.blocks.iter() {
        for &(v, ty) in &blk.params {
            record_def(v, ty, bb, 0)?;
        }
        for (idx, &iid) in blk.insts.iter().enumerate() {
            let inst = graph.insts.get(iid).ok_or(VerifyErr::BadInst(iid))?;
            if !seen_inst.insert(iid) {
                return Err(VerifyErr::DuplicateInst(iid));
            }
            debug_assert!(!inst.op.may_run_python());
            for v in inst.op.uses().into_iter().flatten() {
                ty_of(v)?;
            }
            if let PrimOp::Param { index } = inst.op
                && usize::from(index) >= graph.param_types.len()
            {
                return Err(VerifyErr::BadParam { inst: iid, index });
            }
            let expected_res = graph.op_result_type(&inst.op).map_err(VerifyErr::BadOp)?;
            match (expected_res, inst.result) {
                (Some(et), Some((v, gt))) if et == gt => record_def(v, gt, bb, idx + 1)?,
                (None, None) => {}
                (Some(expected), Some((_, got))) => {
                    return Err(VerifyErr::TypeMismatch { expected, got });
                }
                _ => return Err(VerifyErr::BadInst(iid)),
            }
        }
        for (to, args) in blk.term.succs().into_iter().flatten() {
            if to.index() >= nb {
                return Err(VerifyErr::BadBlock(to));
            }
            if to == graph.entry {
                return Err(VerifyErr::EntryHasPreds);
            }
            let target_params = &graph.blocks[to].params;
            if args.len() != target_params.len() {
                return Err(VerifyErr::ArityMismatch { from: bb, to });
            }
            for (&a, &(_, ty)) in args.iter().zip(target_params) {
                chk_val(a, ty)?;
            }
            preds[to.index()].push(bb.index());
        }
        match &blk.term {
            Terminator::BranchIf { cond, .. } => chk_val(*cond, ValType::Bool)?,
            Terminator::Return(v) => chk_ret(RetSig::Scalar(ty_of(*v)?))?,
            Terminator::ReturnTuple(vs) => {
                if vs.len() < 2 {
                    return Err(VerifyErr::ReturnTypeMismatch);
                }
                let tys = vs
                    .iter()
                    .map(|&v| ty_of(v))
                    .collect::<Result<Vec<_>, _>>()?;
                chk_ret(RetSig::Tuple(tys))?;
            }
            Terminator::Jump { .. } | Terminator::Deopt { .. } => {}
        }
    }

    let idom = compute_idom(graph, &preds)?;
    let mut intervals: Option<(Vec<u32>, Vec<u32>)> = None;
    let mut chk_dom = |use_bb: BlockId, use_pos: usize, val: ValueId| -> Result<(), VerifyErr> {
        let &(def_bb, def_pos) = def_site.get(&val).ok_or(VerifyErr::BadValue(val))?;
        let ok = if def_bb == use_bb {
            def_pos < use_pos
        } else {
            let (tin, tout) =
                intervals.get_or_insert_with(|| dom_intervals(graph.entry.index(), &idom));
            let (d, u) = (def_bb.index(), use_bb.index());
            d != u && tin[d] < tin[u] && tout[u] <= tout[d]
        };
        ok.then_some(())
            .ok_or(VerifyErr::NotDominated { use_bb, val })
    };
    for (bb, blk) in graph.blocks.iter() {
        for (idx, &iid) in blk.insts.iter().enumerate() {
            for v in graph.insts[iid].op.uses().into_iter().flatten() {
                chk_dom(bb, idx + 1, v)?;
            }
        }
        let end = blk.insts.len() + 1;
        for v in blk.term.uses() {
            chk_dom(bb, end, v)?;
        }
    }
    Ok(())
}

pub(crate) fn compute_idom(
    graph: &PrimGraph,
    preds: &[Vec<usize>],
) -> Result<Vec<usize>, VerifyErr> {
    let nb = graph.blocks.len();
    let (mut visited, mut post) = (vec![false; nb], Vec::with_capacity(nb));
    let mut stack = vec![(graph.entry.index(), 0usize)];
    visited[graph.entry.index()] = true;
    while let Some((b, next)) = stack.last_mut() {
        let succs = graph.blocks[BlockId::new(*b)].term.succs();
        if *next < succs.len() {
            let s = succs[*next];
            *next += 1;
            if let Some((to, _)) = s
                && !std::mem::replace(&mut visited[to.index()], true)
            {
                stack.push((to.index(), 0));
            }
        } else {
            post.push(*b);
            stack.pop();
        }
    }
    if let Some(b) = visited.iter().position(|&vis| !vis) {
        return Err(VerifyErr::UnreachableBlock(BlockId::new(b)));
    }
    post.reverse();
    let mut rpo_idx = vec![0usize; nb];
    for (i, &b) in post.iter().enumerate() {
        rpo_idx[b] = i;
    }
    let mut idom = vec![usize::MAX; nb];
    idom[graph.entry.index()] = graph.entry.index();
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| {
        while a != b {
            while rpo_idx[a] > rpo_idx[b] {
                a = idom[a];
            }
            while rpo_idx[b] > rpo_idx[a] {
                b = idom[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &post[1..] {
            if let Some(new_idom) = preds[b]
                .iter()
                .copied()
                .filter(|&p| idom[p] != usize::MAX)
                .reduce(|acc, p| intersect(p, acc, &idom))
                && idom[b] != new_idom
            {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    Ok(idom)
}

pub(crate) fn collect_preds(graph: &PrimGraph) -> Vec<Vec<usize>> {
    let mut preds = vec![Vec::new(); graph.blocks.len()];
    for (bb, blk) in graph.blocks.iter() {
        for (to, _) in blk.term.succs().into_iter().flatten() {
            preds[to.index()].push(bb.index());
        }
    }
    preds
}

/// Collect blocks of the reducible natural loop for backedge `tail -> h`.
/// Returns `None` if a predecessor inside the cycle is not dominated by `h` (irreducible CFG).
fn natural_loop_with(
    h: usize,
    tail: usize,
    preds: &[Vec<usize>],
    dom: impl Fn(usize, usize) -> bool,
) -> Option<Vec<usize>> {
    if h != tail && !dom(h, tail) {
        return None;
    }
    let (mut vis, mut stack, mut nodes) = (vec![false; preds.len()], Vec::new(), vec![h]);
    vis[h] = true;
    if tail != h {
        vis[tail] = true;
        stack.push(tail);
        nodes.push(tail);
    }
    while let Some(x) = stack.pop() {
        for &p in &preds[x] {
            if p != h && !dom(h, p) {
                return None;
            }
            if !std::mem::replace(&mut vis[p], true) {
                stack.push(p);
                nodes.push(p);
            }
        }
    }
    Some(nodes)
}

#[cfg(test)]
thread_local! {
    static DOM_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn dom_intervals(entry: usize, idom: &[usize]) -> (Vec<u32>, Vec<u32>) {
    let n = idom.len();
    let mut off = vec![0usize; n + 1];
    for (b, &p) in idom.iter().enumerate() {
        if b != p {
            off[p + 1] += 1;
        }
    }
    for i in 1..=n {
        off[i] += off[i - 1];
    }
    let mut cur = off[..n].to_vec();
    let mut children = vec![0usize; off[n]];
    for (b, &p) in idom.iter().enumerate() {
        if b != p {
            children[cur[p]] = b;
            cur[p] += 1;
        }
    }
    let (mut tin, mut tout) = (vec![0u32; n], vec![0u32; n]);
    let mut timer = 0u32;
    let mut stack = Vec::with_capacity(n);
    stack.push((entry, false));
    while let Some((u, exit)) = stack.pop() {
        #[cfg(test)]
        DOM_STEPS.with(|c| c.set(c.get() + 1));
        if exit {
            tout[u] = timer;
        } else {
            timer += 1;
            tin[u] = timer;
            stack.push((u, true));
            for &c in &children[off[u]..off[u + 1]] {
                stack.push((c, false));
            }
        }
    }
    (tin, tout)
}

pub(crate) fn strictly_dom(idom: &[usize], def_b: usize, use_b: usize) -> bool {
    let mut cur = use_b;
    while cur != def_b {
        #[cfg(test)]
        DOM_STEPS.with(|c| c.set(c.get() + 1));
        let next = idom[cur];
        if next == cur {
            return false;
        }
        cur = next;
    }
    def_b != use_b
}

pub(crate) fn visit_loop_blocks(
    graph: &PrimGraph,
    preds: &[Vec<usize>],
    idom: &[usize],
    mut visit: impl FnMut(BlockId, BlockId),
) {
    let (tin, tout) = dom_intervals(graph.entry.index(), idom);
    let sdom = |a: usize, b: usize| a != b && tin[a] < tin[b] && tout[b] <= tout[a];
    for (tail, blk) in graph.blocks.iter() {
        for (header, _) in blk.term.succs().into_iter().flatten() {
            if (header == tail || sdom(header.index(), tail.index()))
                && let Some(nodes) = natural_loop_with(header.index(), tail.index(), preds, sdom)
            {
                for node in nodes {
                    visit(header, BlockId::new(node));
                }
            }
        }
    }
}

/// Count guard/deopt branches located inside any natural loop of a verified [`PrimGraph`].
pub fn guards_in_loops(graph: &PrimGraph) -> u64 {
    let preds = collect_preds(graph);
    let Ok(idom) = compute_idom(graph, &preds) else {
        return 0;
    };
    let mut in_loop = vec![false; graph.blocks.len()];
    visit_loop_blocks(graph, &preds, &idom, |_, node| {
        in_loop[node.index()] = true;
    });
    // Only hash the graph when a loop actually holds a fallible Math1 op.
    let mut lowered: Option<bool> = None;
    let is_deopt = |b: BlockId| matches!(graph.blocks[b].term, Terminator::Deopt { .. });
    in_loop
        .iter()
        .enumerate()
        .filter(|&(_, &inside)| inside)
        .map(|(i, _)| {
            let blk = &graph.blocks[BlockId::new(i)];
            let term_guard = match blk.term {
                Terminator::BranchIf {
                    then_bb, else_bb, ..
                } => u64::from(is_deopt(then_bb) || is_deopt(else_bb)),
                Terminator::Deopt { .. } => 1,
                Terminator::Jump { .. } | Terminator::Return(_) | Terminator::ReturnTuple(_) => 0,
            };
            let math_guards = blk
                .insts
                .iter()
                .filter(|&&iid| match graph.insts[iid].op {
                    PrimOp::Unary {
                        op: UnaryOp::Math(m),
                        ..
                    } => {
                        !m.is_pure()
                            && !*lowered.get_or_insert_with(|| graph.domain_guards_lowered())
                    }
                    PrimOp::Binary {
                        op: BinaryOp::Math(m),
                        ..
                    } => !m.is_pure(),
                    PrimOp::Guard { .. } => true,
                    PrimOp::Param { .. }
                    | PrimOp::Constant { .. }
                    | PrimOp::Unary { .. }
                    | PrimOp::Binary { .. }
                    | PrimOp::Compare { .. }
                    | PrimOp::Cast { .. }
                    | PrimOp::SafepointPoll {} => false,
                })
                .count() as u64;
            term_guard + math_guards
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::{BinaryOp, CmpPred};
    use crate::stdlib_math::Math1;

    #[test]
    fn guards_in_loops_single_digest() {
        for (op, count) in [(Math1::Sqrt, 1usize), (Math1::Log, 8), (Math1::Sqrt, 64)] {
            let mut g = PrimGraph::new(vec![ValType::I64, ValType::F64]);
            let (e, n, x0) = (g.entry, g.param(g.entry, 0), g.param(g.entry, 1));
            let (zero, one) = (g.const_i64(e, 0), g.const_i64(e, 1));
            let (hdr, body, exit) = (g.add_block(), g.add_block(), g.add_block());
            let (i, x) = (
                g.add_block_param(hdr, ValType::I64),
                g.add_block_param(hdr, ValType::F64),
            );
            g.set_term(
                e,
                Terminator::Jump {
                    target: hdr,
                    args: vec![zero, x0],
                },
            );
            let cond = g.compare(hdr, CmpPred::Lt, i, n);
            g.set_term(
                hdr,
                Terminator::BranchIf {
                    cond,
                    then_bb: body,
                    then_args: vec![],
                    else_bb: exit,
                    else_args: vec![],
                },
            );
            let mut cur = x;
            for _ in 0..count {
                cur = g.unary(body, UnaryOp::Math(op), cur);
            }
            let ni = g.binary(body, BinaryOp::Add, i, one);
            g.set_term(
                body,
                Terminator::Jump {
                    target: hdr,
                    args: vec![ni, cur],
                },
            );
            g.set_term(exit, Terminator::Return(x));
            let _ = PrimGraph::take_digest_calls();
            let raw = guards_in_loops(&g);
            let raw_calls = PrimGraph::take_digest_calls();
            assert!(
                raw_calls <= 1,
                "{op:?} raw count={count} calls={raw_calls} max=1"
            );
            assert_eq!(raw, count as u64, "raw {op:?} count={count}");
            crate::lower_domain_guards(&mut g);
            let _ = PrimGraph::take_digest_calls();
            let lowered = guards_in_loops(&g);
            let lowered_calls = PrimGraph::take_digest_calls();
            assert!(
                lowered_calls <= 1,
                "{op:?} lowered count={count} calls={lowered_calls} max=1"
            );
            assert_eq!(lowered, count as u64, "lowered {op:?} count={count}");
            let _ = g.unary(body, UnaryOp::Math(op), cur);
            let _ = PrimGraph::take_digest_calls();
            let edited = guards_in_loops(&g);
            let edited_calls = PrimGraph::take_digest_calls();
            assert!(
                edited_calls <= 1,
                "{op:?} edited count={count} calls={edited_calls} max=1"
            );
            assert_eq!(
                edited,
                (count * 2 + 1) as u64,
                "edited {op:?} count={count}"
            );
        }
    }

    #[test]
    fn dom_dyn_div_chain_linear() {
        for op in [BinaryOp::FloorDiv, BinaryOp::Mod] {
            for n in [2usize, 64, 128] {
                let mut g = PrimGraph::new_i64(2);
                let (e, x, y) = (g.entry, g.param(g.entry, 0), g.param(g.entry, 1));
                let mut acc = x;
                for _ in 0..n {
                    let q = g.binary(e, op, x, y);
                    acc = g.binary(e, BinaryOp::Add, acc, q);
                }
                g.set_term(e, Terminator::Return(acc));
                crate::lower_domain_guards(&mut g);
                let preds = collect_preds(&g);
                let idom = compute_idom(&g, &preds)
                    .unwrap_or_else(|e| panic!("compute_idom failed for {op:?} n={n}: {e:?}"));
                let _ = DOM_STEPS.with(|c| c.replace(0));
                verify_graph(&g)
                    .unwrap_or_else(|e| panic!("verify_graph failed for {op:?} n={n}: {e:?}"));
                let v_steps = DOM_STEPS.with(|c| c.replace(0));
                let mut found = 0usize;
                visit_loop_blocks(&g, &preds, &idom, |_, _| found += 1);
                let steps = DOM_STEPS.with(|c| c.get());
                let max_steps = g.blocks.len() * 2 + 2;
                assert_eq!(found, 0, "straight-line {op:?} n={n} found loop blocks");
                assert!(
                    v_steps <= max_steps,
                    "verify_graph dom non-linear for {op:?} n={n}: steps={v_steps} max={max_steps} blocks={}",
                    g.blocks.len()
                );
                assert!(
                    steps <= max_steps,
                    "dom analysis non-linear for {op:?} n={n}: steps={steps} max={max_steps} blocks={}",
                    g.blocks.len()
                );
            }
        }
    }
}
