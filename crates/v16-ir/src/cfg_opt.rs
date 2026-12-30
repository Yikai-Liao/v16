// SPDX-License-Identifier: MIT
//! O(N) CFG compaction, block-parameter pruning, jump threading, block merging, and effect DCE.
// Ref: Braun et al. (CC 2013) — trivial/invariant block-parameter elimination
// Ref: Cooper-Harvey-Kennedy (2001) — dominance helpers reused from verify.rs

use std::collections::VecDeque;

use cranelift_entity::{EntityRef, EntitySet, PrimaryMap, SecondaryMap};

use crate::graph::{Block, PrimGraph, Terminator};
use crate::op::{OpEffect, PrimOp};
use crate::rep::{BlockId, InstId, ValType, ValueId};
use crate::verify::{collect_preds, compute_idom, strictly_dom};

pub(crate) type RepMap = SecondaryMap<ValueId, Option<ValueId>>;

pub(crate) fn is_pure(g: &PrimGraph, op: PrimOp) -> bool {
    match op.effect() {
        OpEffect::Pure => true,
        OpEffect::MayDeopt => {
            let v = op.uses().into_iter().flatten().next();
            op.is_pure_for_operands(v.map_or(ValType::I64, |id| g.value_types[id]))
        }
        OpEffect::MayRunPython | OpEffect::MemWrite => false,
    }
}

pub(crate) fn resolve(rep: &RepMap, mut v: ValueId) -> ValueId {
    while let Some(n) = rep[v].filter(|&n| n != v) {
        v = n;
    }
    v
}

pub(crate) fn apply_rep(g: &mut PrimGraph, rep: &RepMap) {
    let f = |v| resolve(rep, v);
    for blk in g.blocks.values_mut() {
        for &i in &blk.insts {
            g.insts[i].op = g.insts[i].op.map_uses(f);
        }
        match &mut blk.term {
            Terminator::BranchIf { cond, .. } | Terminator::Return(cond) => *cond = f(*cond),
            Terminator::ReturnTuple(vs) => {
                for v in vs.iter_mut() {
                    *v = f(*v);
                }
            }
            Terminator::Jump { .. } | Terminator::Deopt { .. } => {}
        }
        for (_, args) in blk.term.succs_mut().into_iter().flatten() {
            for v in args {
                *v = f(*v);
            }
        }
    }
}

pub(crate) fn compact_cfg(g: &mut PrimGraph) -> bool {
    let (mut vis, mut q) = (EntitySet::new(), VecDeque::from([g.entry]));
    vis.insert(g.entry);
    while let Some(bb) = q.pop_front() {
        for (to, _) in g.blocks[bb].term.succs().into_iter().flatten() {
            if vis.insert(to) {
                q.push_back(to);
            }
        }
    }
    let mut bmap = SecondaryMap::<BlockId, Option<BlockId>>::new();
    let (mut nb, mut ni) = (PrimaryMap::new(), PrimaryMap::new());
    for (bb, blk) in g.blocks.iter() {
        if vis.contains(bb) {
            let insts = blk.insts.iter().map(|&i| ni.push(g.insts[i])).collect();
            let b = Block {
                params: blk.params.clone(),
                insts,
                term: blk.term.clone(),
            };
            bmap[bb] = Some(nb.push(b));
        }
    }
    for blk in nb.values_mut() {
        for (to, _) in blk.term.succs_mut().into_iter().flatten() {
            *to = bmap[*to].expect("live");
        }
    }
    let ch = nb.len() != g.blocks.len() || ni.len() != g.insts.len();
    g.entry = bmap[g.entry].expect("entry live");
    (g.blocks, g.insts) = (nb, ni);
    ch
}

fn retain_params(g: &mut PrimGraph, keep: &SecondaryMap<BlockId, Vec<bool>>) -> bool {
    let mut ch = false;
    for (bb, blk) in g.blocks.iter_mut() {
        let (mut i, n) = (0, blk.params.len());
        blk.params.retain(|_| {
            i += 1;
            keep[bb][i - 1]
        });
        ch |= blk.params.len() != n;
    }
    if ch {
        for blk in g.blocks.values_mut() {
            for (to, args) in blk.term.succs_mut().into_iter().flatten() {
                let mut i = 0;
                args.retain(|_| {
                    i += 1;
                    keep[*to][i - 1]
                });
            }
        }
    }
    ch
}

fn inc_args(g: &PrimGraph) -> SecondaryMap<BlockId, Vec<Vec<ValueId>>> {
    let mut inc = SecondaryMap::new();
    for (b, blk) in g.blocks.iter() {
        inc[b] = vec![Vec::new(); blk.params.len()];
    }
    for blk in g.blocks.values() {
        for (to, args) in blk.term.succs().into_iter().flatten() {
            for (k, &a) in args.iter().enumerate() {
                inc[to][k].push(a);
            }
        }
    }
    inc
}

#[derive(Clone)]
enum MapArg {
    Param(usize),
    Val(ValueId),
}

/// O(N) cycle-safe forwarding-trampoline compression and target rewrite.
fn thread_trampolines(g: &mut PrimGraph) -> bool {
    let mut total_uses = SecondaryMap::<ValueId, usize>::new();
    for blk in g.blocks.values() {
        for &i in &blk.insts {
            for v in g.insts[i].op.uses().into_iter().flatten() {
                total_uses[v] += 1;
            }
        }
        for &v in blk.term.direct_uses() {
            total_uses[v] += 1;
        }
        for (_, ea) in blk.term.succs().into_iter().flatten() {
            for &v in ea {
                total_uses[v] += 1;
            }
        }
    }
    let mut direct = SecondaryMap::<BlockId, Option<(BlockId, Vec<MapArg>)>>::new();
    for (t, blk) in g.blocks.iter() {
        if t == g.entry || !blk.insts.is_empty() {
            continue;
        }
        let Terminator::Jump { target, args } = &blk.term else {
            continue;
        };
        if *target == t {
            continue;
        }
        let tp = &blk.params;
        let ok = tp.iter().all(|&(p, _)| {
            let self_uses = args.iter().filter(|&&a| a == p).count();
            total_uses[p] == self_uses
        });
        if ok {
            let map = args
                .iter()
                .map(|&a| match tp.iter().position(|&(p, _)| p == a) {
                    Some(k) => MapArg::Param(k),
                    None => MapArg::Val(a),
                })
                .collect();
            direct[t] = Some((*target, map));
        }
    }
    let mut state = SecondaryMap::<BlockId, u8>::new();
    let mut resolved = SecondaryMap::<BlockId, Option<(BlockId, Vec<MapArg>)>>::new();
    for start in g.blocks.keys() {
        if state[start] != 0 || direct[start].is_none() {
            continue;
        }
        let mut chain = Vec::new();
        let mut cur = start;
        let base = loop {
            if state[cur] == 2 {
                break resolved[cur].clone();
            }
            if state[cur] == 1 {
                break None;
            }
            let Some(step) = direct[cur].clone() else {
                break None;
            };
            state[cur] = 1;
            chain.push(cur);
            cur = step.0;
        };
        let mut acc = base;
        for node in chain.into_iter().rev() {
            let (next_bb, next_map) = direct[node].clone().expect("tramp");
            let composed = match &acc {
                Some((dst, dmap)) if *dst != node => {
                    let m = dmap
                        .iter()
                        .map(|a| match *a {
                            MapArg::Param(k) => next_map[k].clone(),
                            MapArg::Val(v) => MapArg::Val(v),
                        })
                        .collect();
                    Some((*dst, m))
                }
                Some(_) => None,
                None => Some((next_bb, next_map)),
            };
            resolved[node] = composed.clone();
            acc = composed;
            state[node] = 2;
        }
    }
    let mut ch = false;
    for (bb, blk) in g.blocks.iter_mut() {
        if resolved[bb].is_some() {
            continue;
        }
        for (dst, ea) in blk.term.succs_mut().into_iter().flatten() {
            if let Some((final_bb, fargs)) = &resolved[*dst]
                && *final_bb != *dst
            {
                *ea = fargs
                    .iter()
                    .map(|a| match *a {
                        MapArg::Param(k) => ea[k],
                        MapArg::Val(v) => v,
                    })
                    .collect();
                *dst = *final_bb;
                ch = true;
            }
        }
    }
    ch
}

/// O(N) forward single-predecessor block merging without per-merge compaction.
fn merge_single_pred(g: &mut PrimGraph) -> bool {
    let mut pred_cnt = SecondaryMap::<BlockId, usize>::new();
    for blk in g.blocks.values() {
        for (to, _) in blk.term.succs().into_iter().flatten() {
            pred_cnt[to] += 1;
        }
    }
    let (mut dead, mut rep) = (EntitySet::new(), RepMap::new());
    for pred in g.blocks.keys().collect::<Vec<_>>() {
        if dead.contains(pred) {
            continue;
        }
        while let Terminator::Jump { target: succ, args } = g.blocks[pred].term.clone() {
            if succ == pred || succ == g.entry || dead.contains(succ) || pred_cnt[succ] != 1 {
                break;
            }
            for ((p, _), a) in g.blocks[succ].params.drain(..).zip(args) {
                rep[p] = Some(resolve(&rep, a));
            }
            let si = std::mem::take(&mut g.blocks[succ].insts);
            let st = std::mem::replace(&mut g.blocks[succ].term, Terminator::Deopt { reason: 0 });
            g.blocks[pred].insts.extend(si);
            g.blocks[pred].term = st;
            dead.insert(succ);
        }
    }
    if dead.is_empty() {
        return false;
    }
    apply_rep(g, &rep);
    true
}

/// Pass (b): dead/invariant block-param pruning, O(N) jump threading, and single-pred merging.
pub fn prune_cfg(g: &mut PrimGraph) -> bool {
    let (mut ch, preds, mut inc) = (compact_cfg(g), collect_preds(g), inc_args(g));
    if let Ok(idom) = compute_idom(g, &preds) {
        #[derive(Clone, Copy, PartialEq, Eq, Default)]
        enum Lat {
            #[default]
            Top,
            Val(ValueId),
            Bot,
        }
        let mut lat = SecondaryMap::new();
        let mut def_b = SecondaryMap::<ValueId, Option<BlockId>>::new();
        for v in g.value_types.keys() {
            lat[v] = Lat::Val(v);
        }
        for (bb, blk) in g.blocks.iter() {
            for &(v, _) in &blk.params {
                (lat[v], def_b[v]) = (Lat::Top, Some(bb));
            }
            for &i in &blk.insts {
                if let Some((v, _)) = g.insts[i].result {
                    def_b[v] = Some(bb);
                }
            }
        }
        let mut dirty = true;
        while dirty {
            dirty = false;
            for (bb, blk) in g.blocks.iter() {
                for (k, &(p, _)) in blk.params.iter().enumerate() {
                    let mut acc = Lat::Top;
                    for &x in &inc[bb][k] {
                        if x != p {
                            acc = match (acc, lat[x]) {
                                (r, Lat::Top) => r,
                                (Lat::Top, y) => y,
                                (Lat::Val(u), Lat::Val(y)) if u == y => Lat::Val(u),
                                _ => Lat::Bot,
                            };
                        }
                    }
                    dirty |= std::mem::replace(&mut lat[p], acc) != acc;
                }
            }
        }
        let (mut rep, mut keep) = (RepMap::new(), SecondaryMap::new());
        for (bb, blk) in g.blocks.iter() {
            keep[bb] = vec![true; blk.params.len()];
            for (k, &(p, _)) in blk.params.iter().enumerate() {
                if let Lat::Val(u) = lat[p]
                    && def_b[u].is_some_and(|d| strictly_dom(&idom, d.index(), bb.index()))
                {
                    (rep[p], keep[bb][k]) = (Some(u), false);
                }
            }
        }
        if retain_params(g, &keep) {
            apply_rep(g, &rep);
            (inc, ch) = (inc_args(g), true);
        }
    }
    let mut slot = SecondaryMap::<ValueId, Option<(BlockId, usize)>>::new();
    for (bb, blk) in g.blocks.iter() {
        for (k, &(v, _)) in blk.params.iter().enumerate() {
            slot[v] = Some((bb, k));
        }
    }
    let (mut live, mut wl) = (EntitySet::new(), Vec::new());
    let mark = |v: ValueId, l: &mut EntitySet<ValueId>, wl: &mut Vec<ValueId>| {
        if slot[v].is_some() && l.insert(v) {
            wl.push(v);
        }
    };
    for blk in g.blocks.values() {
        for &i in &blk.insts {
            for v in g.insts[i].op.uses().into_iter().flatten() {
                mark(v, &mut live, &mut wl);
            }
        }
        for &v in blk.term.direct_uses() {
            mark(v, &mut live, &mut wl);
        }
    }
    while let Some(v) = wl.pop() {
        let (bb, k) = slot[v].expect("param");
        for &a in &inc[bb][k] {
            mark(a, &mut live, &mut wl);
        }
    }
    let mut keep = SecondaryMap::new();
    for (bb, blk) in g.blocks.iter() {
        keep[bb] = blk.params.iter().map(|&(v, _)| live.contains(v)).collect();
    }
    ch |= retain_params(g, &keep);
    if thread_trampolines(g) {
        compact_cfg(g);
        ch = true;
    }
    ch |= merge_single_pred(g);
    ch | compact_cfg(g)
}

/// Pass (e): backward dead code elimination retaining all non-pure (`MayDeopt`+) instructions.
pub fn dce(g: &mut PrimGraph) -> bool {
    let mut def_i = SecondaryMap::<ValueId, Option<InstId>>::new();
    for blk in g.blocks.values() {
        for &i in &blk.insts {
            if let Some((v, _)) = g.insts[i].result {
                def_i[v] = Some(i);
            }
        }
    }
    let (mut live, mut wl) = (EntitySet::new(), Vec::new());
    let mark = |v: ValueId, l: &mut EntitySet<InstId>, wl: &mut Vec<InstId>| {
        if let Some(d) = def_i[v]
            && l.insert(d)
        {
            wl.push(d);
        }
    };
    for blk in g.blocks.values() {
        for &i in &blk.insts {
            if !is_pure(g, g.insts[i].op) && live.insert(i) {
                wl.push(i);
            }
        }
        for &v in blk.term.direct_uses() {
            mark(v, &mut live, &mut wl);
        }
        for (_, args) in blk.term.succs().into_iter().flatten() {
            for &v in args {
                mark(v, &mut live, &mut wl);
            }
        }
    }
    while let Some(i) = wl.pop() {
        for v in g.insts[i].op.uses().into_iter().flatten() {
            mark(v, &mut live, &mut wl);
        }
    }
    let mut ch = false;
    for blk in g.blocks.values_mut() {
        let n = blk.insts.len();
        blk.insts.retain(|&i| live.contains(i));
        ch |= blk.insts.len() != n;
    }
    ch
}
