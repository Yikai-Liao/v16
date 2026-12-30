// SPDX-License-Identifier: MIT
//! Cooper-Harvey-Kennedy dominance, SSA uniqueness, and algebraic type verification.

use std::collections::{BTreeMap, BTreeSet};

use cranelift_entity::EntityRef;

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

fn term_succs(term: &Terminator) -> Vec<(BlockId, &[ValueId])> {
    match term {
        Terminator::Jump { target, args } => vec![(*target, args.as_slice())],
        Terminator::BranchIf {
            then_bb,
            then_args,
            else_bb,
            else_args,
            ..
        } => {
            vec![
                (*then_bb, then_args.as_slice()),
                (*else_bb, else_args.as_slice()),
            ]
        }
        Terminator::Return(_) | Terminator::ReturnPair(..) | Terminator::Deopt { .. } => vec![],
    }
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
    let mut ret_ty: Option<(ValType, Option<ValType>)> = None;

    let chk_val = |v: ValueId, exp: ValType| -> Result<(), VerifyErr> {
        let got = graph
            .value_types
            .get(v)
            .copied()
            .ok_or(VerifyErr::BadValue(v))?;
        if got != exp {
            return Err(VerifyErr::TypeMismatch { expected: exp, got });
        }
        Ok(())
    };
    let mut record_def =
        |v: ValueId, ty: ValType, bb: BlockId, pos: usize| -> Result<(), VerifyErr> {
            chk_val(v, ty)?;
            if def_site.insert(v, (bb, pos)).is_some() {
                return Err(VerifyErr::DuplicateDef(v));
            }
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
                if graph.value_types.get(v).is_none() {
                    return Err(VerifyErr::BadValue(v));
                }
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
        for (to, args) in term_succs(&blk.term) {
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
            Terminator::Return(v) => {
                let t = graph
                    .value_types
                    .get(*v)
                    .copied()
                    .ok_or(VerifyErr::BadValue(*v))?;
                if ret_ty
                    .replace((t, None))
                    .is_some_and(|prev| prev != (t, None))
                {
                    return Err(VerifyErr::ReturnTypeMismatch);
                }
            }
            Terminator::ReturnPair(a, b) => {
                let ta = graph
                    .value_types
                    .get(*a)
                    .copied()
                    .ok_or(VerifyErr::BadValue(*a))?;
                let tb = graph
                    .value_types
                    .get(*b)
                    .copied()
                    .ok_or(VerifyErr::BadValue(*b))?;
                if ret_ty
                    .replace((ta, Some(tb)))
                    .is_some_and(|prev| prev != (ta, Some(tb)))
                {
                    return Err(VerifyErr::ReturnTypeMismatch);
                }
            }
            Terminator::Jump { .. } | Terminator::Deopt { .. } => {}
        }
    }

    // Reachability DFS + reverse post-order for Cooper-Harvey-Kennedy dominators.
    let idom = compute_idom(graph, &preds)?;
    let chk_dom = |use_bb: BlockId, use_pos: usize, val: ValueId| -> Result<(), VerifyErr> {
        let &(def_bb, def_pos) = def_site.get(&val).ok_or(VerifyErr::BadValue(val))?;
        let ok = if def_bb == use_bb {
            def_pos < use_pos
        } else {
            strictly_dom(&idom, def_bb.index(), use_bb.index())
        };
        if ok {
            Ok(())
        } else {
            Err(VerifyErr::NotDominated { use_bb, val })
        }
    };
    for (bb, blk) in graph.blocks.iter() {
        for (idx, &iid) in blk.insts.iter().enumerate() {
            for v in graph.insts[iid].op.uses().into_iter().flatten() {
                chk_dom(bb, idx + 1, v)?;
            }
        }
        let end = blk.insts.len() + 1;
        match &blk.term {
            Terminator::Jump { args, .. } => {
                for &a in args {
                    chk_dom(bb, end, a)?;
                }
            }
            Terminator::BranchIf {
                cond,
                then_args,
                else_args,
                ..
            } => {
                chk_dom(bb, end, *cond)?;
                for &a in then_args.iter().chain(else_args) {
                    chk_dom(bb, end, a)?;
                }
            }
            Terminator::Return(v) => chk_dom(bb, end, *v)?,
            Terminator::ReturnPair(a, b) => {
                chk_dom(bb, end, *a)?;
                chk_dom(bb, end, *b)?;
            }
            Terminator::Deopt { .. } => {}
        }
    }
    Ok(())
}

fn compute_idom(graph: &PrimGraph, preds: &[Vec<usize>]) -> Result<Vec<usize>, VerifyErr> {
    let nb = graph.blocks.len();
    let (mut visited, mut post) = (vec![false; nb], Vec::with_capacity(nb));
    fn dfs(b: usize, g: &PrimGraph, vis: &mut [bool], post: &mut Vec<usize>) {
        if vis[b] {
            return;
        }
        vis[b] = true;
        for (s, _) in term_succs(&g.blocks[BlockId::new(b)].term) {
            dfs(s.index(), g, vis, post);
        }
        post.push(b);
    }
    dfs(graph.entry.index(), graph, &mut visited, &mut post);
    for (b, &vis) in visited.iter().enumerate() {
        if !vis {
            return Err(VerifyErr::UnreachableBlock(BlockId::new(b)));
        }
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
            let mut new_idom = usize::MAX;
            for &p in &preds[b] {
                if idom[p] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        p
                    } else {
                        intersect(p, new_idom, &idom)
                    };
                }
            }
            if new_idom != usize::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    Ok(idom)
}

fn strictly_dom(idom: &[usize], def_b: usize, use_b: usize) -> bool {
    let mut cur = use_b;
    while cur != def_b {
        let next = idom[cur];
        if next == cur {
            return false;
        }
        cur = next;
    }
    def_b != use_b
}

/// Count guard/deopt branches located inside any natural loop of a verified [`PrimGraph`].
pub fn guards_in_loops(graph: &PrimGraph) -> u64 {
    let nb = graph.blocks.len();
    let mut preds = vec![Vec::new(); nb];
    for (bb, blk) in graph.blocks.iter() {
        for (to, _) in term_succs(&blk.term) {
            preds[to.index()].push(bb.index());
        }
    }
    let Ok(idom) = compute_idom(graph, &preds) else {
        return 0;
    };
    let mut in_loop = vec![false; nb];
    for (bb, blk) in graph.blocks.iter() {
        let u = bb.index();
        for (to, _) in term_succs(&blk.term) {
            let h = to.index();
            if h == u || strictly_dom(&idom, h, u) {
                let mut vis = vec![false; nb];
                vis[h] = true;
                let mut stack = Vec::new();
                if u != h {
                    vis[u] = true;
                    stack.push(u);
                }
                while let Some(x) = stack.pop() {
                    for &p in &preds[x] {
                        if !vis[p] {
                            vis[p] = true;
                            stack.push(p);
                        }
                    }
                }
                for (dst, src) in in_loop.iter_mut().zip(vis) {
                    *dst |= src;
                }
            }
        }
    }
    let is_deopt = |b: BlockId| matches!(graph.blocks[b].term, Terminator::Deopt { .. });
    in_loop
        .iter()
        .enumerate()
        .filter(|&(i, &inside)| {
            inside
                && match graph.blocks[BlockId::new(i)].term {
                    Terminator::BranchIf {
                        then_bb, else_bb, ..
                    } => is_deopt(then_bb) || is_deopt(else_bb),
                    Terminator::Deopt { .. } => true,
                    Terminator::Jump { .. }
                    | Terminator::Return(_)
                    | Terminator::ReturnPair(..) => false,
                }
        })
        .count() as u64
}
