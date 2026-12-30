// SPDX-License-Identifier: MIT
//! Fused flat-CFG dom-preorder reducer over a verified [`PrimGraph`].
// Ref: V8 Turboshaft (2025, v8/src/compiler/turboshaft/value-numbering-reducer.h) — flat-CFG single-pass reducer
// Ref: Cranelift aegraph (Fallin 2023-2025, cranelift/codegen/src/egraph/elaborate.rs & scoped_hash_map.rs) — dom-preorder scoped GVN + loop_stack LICM elaboration
// Ref: Braun et al. (CC 2013) — trivial/invariant block-parameter pruning
// Ref: Cooper-Harvey-Kennedy (2001) — dominators & natural loops reused from verify.rs

use std::collections::{BTreeMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};

use cranelift_entity::{EntityRef, EntitySet, PrimaryMap, SecondaryMap};

use crate::algebra::{BinaryOp, CmpPred, eval_binary, eval_cast, eval_unary};
use crate::graph::{Block, PrimGraph, Terminator};
use crate::op::{OpEffect, PrimOp};
use crate::rep::{BlockId, ConstVal, InstId, Val, ValType, ValueId};
use crate::verify::{collect_preds, compute_idom, natural_loop, strictly_dom, verify_graph};

/// Node-count and LICM metrics returned by [`optimize_graph`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OptStats {
    pub nodes_before: u32,
    pub nodes_after: u32,
    pub guards_hoisted_licm: u32,
}

const FOLD: u8 = 1;
const GVN: u8 = 2;
const LICM: u8 = 4;
type OpTbl = BTreeMap<u64, Vec<(PrimOp, ValueId)>>;
type RepMap = SecondaryMap<ValueId, Option<ValueId>>;

fn tbl_put(tbl: &mut OpTbl, op: PrimOp, v: ValueId) -> Result<ValueId, (u64, ValueId)> {
    let mut h = DefaultHasher::new();
    op.hash(&mut h);
    let k = h.finish();
    let b = tbl.entry(k).or_default();
    match b.iter().find(|&&(e, _)| e == op) {
        Some(&(_, p)) => Ok(p),
        None => (b.push((op, v)), Err((k, v))).1,
    }
}

fn tbl_undo(tbl: &mut OpTbl, undo: Vec<(u64, ValueId)>) {
    for (k, v) in undo {
        if let Some(b) = tbl.get_mut(&k) {
            b.retain(|&(_, x)| x != v);
        }
    }
}

fn is_pure(g: &PrimGraph, op: PrimOp) -> bool {
    match op.effect() {
        OpEffect::Pure => true,
        OpEffect::MayDeopt => {
            let v = op.uses().into_iter().flatten().next();
            op.is_pure_for_operands(v.map_or(ValType::I64, |id| g.value_types[id]))
        }
        OpEffect::MayRunPython | OpEffect::MemWrite => false,
    }
}

fn succs_mut(t: &mut Terminator) -> [Option<(&mut BlockId, &mut Vec<ValueId>)>; 2] {
    match t {
        Terminator::Jump { target, args } => [Some((target, args)), None],
        Terminator::BranchIf {
            then_bb,
            then_args,
            else_bb,
            else_args,
            ..
        } => [Some((then_bb, then_args)), Some((else_bb, else_args))],
        Terminator::Return(_) | Terminator::ReturnPair(..) | Terminator::Deopt { .. } => {
            [None, None]
        }
    }
}

fn resolve(rep: &RepMap, mut v: ValueId) -> ValueId {
    while let Some(n) = rep[v].filter(|&n| n != v) {
        v = n;
    }
    v
}

fn remap_op(op: PrimOp, f: &impl Fn(ValueId) -> ValueId) -> PrimOp {
    match op {
        PrimOp::Param { index } => PrimOp::Param { index },
        PrimOp::Constant { val } => PrimOp::Constant { val },
        PrimOp::Unary { op, val } => PrimOp::Unary { op, val: f(val) },
        PrimOp::Binary { op, lhs, rhs } => PrimOp::Binary {
            op,
            lhs: f(lhs),
            rhs: f(rhs),
        },
        PrimOp::Compare { pred, lhs, rhs } => PrimOp::Compare {
            pred,
            lhs: f(lhs),
            rhs: f(rhs),
        },
        PrimOp::Cast { to, val } => PrimOp::Cast { to, val: f(val) },
        PrimOp::SafepointPoll {} => PrimOp::SafepointPoll {},
    }
}

fn apply_rep(g: &mut PrimGraph, rep: &RepMap) {
    let f = |v| resolve(rep, v);
    for blk in g.blocks.values_mut() {
        blk.insts
            .iter()
            .for_each(|&i| g.insts[i].op = remap_op(g.insts[i].op, &f));
        match &mut blk.term {
            Terminator::BranchIf { cond, .. } | Terminator::Return(cond) => *cond = f(*cond),
            Terminator::ReturnPair(a, b) => (*a, *b) = (f(*a), f(*b)),
            Terminator::Jump { .. } | Terminator::Deopt { .. } => {}
        }
        succs_mut(&mut blk.term)
            .into_iter()
            .flatten()
            .for_each(|(_, a)| a.iter_mut().for_each(|v| *v = f(*v)));
    }
}

fn compact_cfg(g: &mut PrimGraph) -> bool {
    let (mut vis, mut q) = (EntitySet::new(), VecDeque::from([g.entry]));
    vis.insert(g.entry);
    while let Some(bb) = q.pop_front() {
        for (to, _) in g.blocks[bb].term.succs().into_iter().flatten() {
            if vis.insert(to) {
                q.push_back(to);
            }
        }
    }
    let (mut bmap, mut nb, mut ni) = (
        SecondaryMap::<BlockId, Option<BlockId>>::new(),
        PrimaryMap::new(),
        PrimaryMap::new(),
    );
    for (bb, blk) in g.blocks.iter().filter(|&(b, _)| vis.contains(b)) {
        let insts = blk.insts.iter().map(|&i| ni.push(g.insts[i])).collect();
        bmap[bb] = Some(nb.push(Block {
            params: blk.params.clone(),
            insts,
            term: blk.term.clone(),
        }));
    }
    nb.values_mut().for_each(|b| {
        succs_mut(&mut b.term)
            .into_iter()
            .flatten()
            .for_each(|(t, _)| *t = bmap[*t].expect("live"))
    });
    let ch = nb.len() != g.blocks.len() || ni.len() != g.insts.len();
    g.entry = bmap[g.entry].expect("entry live");
    (g.blocks, g.insts) = (nb, ni);
    ch
}

fn fold_eval(
    g: &PrimGraph,
    op: PrimOp,
    cs: &SecondaryMap<ValueId, Option<ConstVal>>,
) -> Option<Result<ConstVal, ValueId>> {
    let to_c = |v: Val| match v {
        Val::I64(x) => ConstVal::I64(x),
        Val::F64(x) => ConstVal::f64(x),
        Val::Bool(b) => ConstVal::Bool(b),
    };
    let ic = |v| {
        if let Some(ConstVal::I64(n)) = cs[v] {
            Some(n)
        } else {
            None
        }
    };
    match op {
        PrimOp::Param { .. } | PrimOp::Constant { .. } | PrimOp::SafepointPoll {} => None,
        PrimOp::Unary { op, val } => eval_unary(op, cs[val]?.to_val()).map(|x| Ok(to_c(x))),
        PrimOp::Cast { to, val } => eval_cast(cs[val]?.to_val(), to).map(|x| Ok(to_c(x))),
        PrimOp::Binary { op, lhs, rhs } => {
            if let (Some(a), Some(b)) = (cs[lhs], cs[rhs]) {
                return eval_binary(op, a.to_val(), b.to_val()).map(|x| Ok(to_c(x)));
            }
            if g.value_types[lhs] != ValType::I64 {
                return None;
            }
            use BinaryOp as B;
            match (op, ic(lhs), ic(rhs)) {
                (B::Add | B::Sub | B::BitOr | B::BitXor | B::Shl | B::Shr, _, Some(0))
                | (B::Mul | B::FloorDiv, _, Some(1))
                | (B::BitAnd, _, Some(-1)) => Some(Err(lhs)),
                (B::Add | B::BitOr | B::BitXor, Some(0), _)
                | (B::Mul, Some(1), _)
                | (B::BitAnd, Some(-1), _) => Some(Err(rhs)),
                (B::Mul | B::BitAnd, _, Some(0)) | (B::Mul | B::BitAnd, Some(0), _) => {
                    Some(Ok(ConstVal::I64(0)))
                }
                (B::Sub | B::BitXor, _, _) if lhs == rhs => Some(Ok(ConstVal::I64(0))),
                (B::BitAnd | B::BitOr, _, _) if lhs == rhs => Some(Err(lhs)),
                _ => None,
            }
        }
        PrimOp::Compare { pred, lhs, rhs } => {
            if let (Some(a), Some(b)) = (cs[lhs], cs[rhs]) {
                let r = match (a.to_val(), b.to_val()) {
                    (Val::I64(x), Val::I64(y)) => pred.eval_i64(x, y),
                    (Val::F64(x), Val::F64(y)) => pred.eval_f64(x, y),
                    _ => return None,
                };
                return Some(Ok(ConstVal::Bool(r)));
            }
            let eq = matches!(pred, CmpPred::Eq | CmpPred::Le | CmpPred::Ge);
            (lhs == rhs && g.value_types[lhs] == ValType::I64).then_some(Ok(ConstVal::Bool(eq)))
        }
    }
}

struct LoopFrame {
    header: BlockId,
    body: EntitySet<BlockId>,
    ph: Option<BlockId>,
    prefix_bb: Option<BlockId>,
    undo: Vec<(u64, ValueId)>,
}

struct ElabCtx {
    mode: u8,
    changed: bool,
    guards: u32,
    cs: SecondaryMap<ValueId, Option<ConstVal>>,
    rep: RepMap,
    def_b: SecondaryMap<ValueId, Option<BlockId>>,
    env: OpTbl,
    entry_tbl: OpTbl,
    entry_prefix: Vec<InstId>,
    preds: Vec<Vec<usize>>,
    kids: SecondaryMap<BlockId, Vec<BlockId>>,
    loops: SecondaryMap<BlockId, Option<EntitySet<BlockId>>>,
    stack: Vec<LoopFrame>,
}

fn deopt_reason(g: &PrimGraph, b: BlockId) -> Option<u32> {
    let Terminator::Deopt { reason } = g.blocks[b].term else {
        return None;
    };
    (g.blocks[b].params.is_empty() && g.blocks[b].insts.is_empty()).then_some(reason)
}

fn mark_outer(stack: &mut [LoopFrame], k: usize, new_bb: BlockId) {
    let h = stack[k].header;
    stack
        .iter_mut()
        .take(k)
        .filter(|f| f.body.contains(h))
        .for_each(|f| {
            f.body.insert(new_bb);
        });
}

impl ElabCtx {
    fn get_ph(&mut self, g: &mut PrimGraph, k: usize) -> BlockId {
        if let Some(p) = self.stack[k].ph {
            return p;
        }
        let (h, body) = (self.stack[k].header, self.stack[k].body.clone());
        let mut out = Vec::new();
        for &p in &self.preds[h.index()] {
            let pb = BlockId::new(p);
            if !body.contains(pb) && !out.contains(&pb) {
                out.push(pb);
            }
        }
        let ph = if out.len() == 1
            && matches!(g.blocks[out[0]].term, Terminator::Jump { target, .. } if target == h)
        {
            out[0]
        } else {
            let ph = g.add_block();
            let args = g.blocks[h]
                .params
                .clone()
                .into_iter()
                .map(|(_, ty)| g.add_block_param(ph, ty))
                .collect();
            for p in out {
                succs_mut(&mut g.blocks[p].term)
                    .into_iter()
                    .flatten()
                    .filter(|(t, _)| **t == h)
                    .for_each(|(t, _)| *t = ph);
            }
            g.blocks[ph].term = Terminator::Jump { target: h, args };
            mark_outer(&mut self.stack, k, ph);
            ph
        };
        self.stack[k].ph = Some(ph);
        ph
    }

    fn inv_for(&self, k: usize, op: PrimOp) -> bool {
        op.uses()
            .into_iter()
            .flatten()
            .all(|u| self.def_b[u].is_some_and(|d| !self.stack[k].body.contains(d)))
    }

    fn walk(&mut self, g: &mut PrimGraph, bb: BlockId) {
        if self.mode & LICM != 0
            && let Some(body) = self.loops[bb].clone()
            && self.preds[bb.index()]
                .iter()
                .any(|&p| !body.contains(BlockId::new(p)))
        {
            self.stack.push(LoopFrame {
                header: bb,
                body,
                ph: None,
                prefix_bb: Some(bb),
                undo: Vec::new(),
            });
        }
        let (mut undo, mut w) = (Vec::new(), 0);
        for r in 0..g.blocks[bb].insts.len() {
            let i = g.blocks[bb].insts[r];
            let mut op = remap_op(g.insts[i].op, &|v| resolve(&self.rep, v));
            g.insts[i].op = op;
            if let Some((v, _)) = g.insts[i].result {
                if let PrimOp::Constant { val } = op {
                    self.cs[v] = Some(val);
                } else if self.mode & FOLD != 0
                    && let Some(act) = fold_eval(g, op, &self.cs)
                {
                    self.changed = true;
                    match act {
                        Ok(val) => {
                            op = PrimOp::Constant { val };
                            (g.insts[i].op, self.cs[v]) = (op, Some(val));
                        }
                        Err(src) => {
                            self.rep[v] = Some(resolve(&self.rep, src));
                            continue;
                        }
                    }
                }
                if self.mode & GVN != 0
                    && matches!(op, PrimOp::Constant { .. } | PrimOp::Param { .. })
                {
                    match tbl_put(&mut self.entry_tbl, op, v) {
                        Ok(prev) => (self.rep[v], self.changed) = (Some(prev), true),
                        Err(_) => {
                            self.changed |= bb != g.entry;
                            self.def_b[v] = Some(g.entry);
                            self.entry_prefix.push(i);
                        }
                    }
                    continue;
                }
                if is_pure(g, op) {
                    let tok = if self.mode & GVN != 0 {
                        match tbl_put(&mut self.env, op, v) {
                            Ok(prev) => {
                                (self.rep[v], self.changed) = (Some(prev), true);
                                continue;
                            }
                            Err(t) => Some(t),
                        }
                    } else {
                        None
                    };
                    let tgt = (self.mode & LICM != 0)
                        .then(|| {
                            (0..self.stack.len())
                                .find(|&k| self.stack[k].body.contains(bb) && self.inv_for(k, op))
                        })
                        .flatten();
                    if let Some(k) = tgt {
                        let p = self.get_ph(g, k);
                        g.blocks[p].insts.push(i);
                        (self.def_b[v], self.changed) = (Some(p), true);
                        if let Some(t) = tok {
                            self.stack[k].undo.push(t);
                        }
                        continue;
                    }
                    if let Some(t) = tok {
                        undo.push(t);
                    }
                }
            }
            if !is_pure(g, op) && self.mode & LICM != 0 {
                let mut hoisted = false;
                for k in 0..self.stack.len() {
                    if self.stack[k].prefix_bb != Some(bb) {
                        continue;
                    }
                    if matches!(op.effect(), OpEffect::MayDeopt)
                        && !matches!(op, PrimOp::SafepointPoll {})
                        && self.inv_for(k, op)
                    {
                        let p = self.get_ph(g, k);
                        g.blocks[p].insts.push(i);
                        if let Some((v, _)) = g.insts[i].result {
                            self.def_b[v] = Some(p);
                        }
                        self.guards += 1;
                        self.changed = true;
                        hoisted = true;
                        break;
                    }
                    self.stack[k].prefix_bb = None;
                }
                if hoisted {
                    continue;
                }
            }
            g.blocks[bb].insts[w] = i;
            w += 1;
        }
        g.blocks[bb].insts.truncate(w);
        if self.mode & FOLD != 0
            && let Terminator::BranchIf {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } = g.blocks[bb].term.clone()
        {
            let go = match self.cs[resolve(&self.rep, cond)] {
                Some(ConstVal::Bool(b)) => Some(b),
                _ if then_bb == else_bb && then_args == else_args => Some(true),
                _ => None,
            };
            if let Some(t) = go {
                let (target, args) = if t {
                    (then_bb, then_args)
                } else {
                    (else_bb, else_args)
                };
                g.blocks[bb].term = Terminator::Jump { target, args };
                self.changed = true;
            }
        }
        if self.mode & LICM != 0 {
            for k in 0..self.stack.len() {
                if self.stack[k].prefix_bb != Some(bb) {
                    continue;
                }
                let next = match g.blocks[bb].term.clone() {
                    Terminator::Jump { target, .. } => Some(target),
                    Terminator::BranchIf {
                        cond,
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                    } if self.def_b[resolve(&self.rep, cond)]
                        .is_some_and(|d| !self.stack[k].body.contains(d)) =>
                    {
                        let pair = deopt_reason(g, else_bb)
                            .map(|r| (false, r, then_bb, then_args))
                            .or_else(|| {
                                deopt_reason(g, then_bb).map(|r| (true, r, else_bb, else_args))
                            });
                        pair.map(|(on_t, r, sbb, sargs)| {
                            let p = self.get_ph(g, k);
                            let old = std::mem::replace(
                                &mut g.blocks[p].term,
                                Terminator::Deopt { reason: 0 },
                            );
                            let (nph, db) = (g.add_block(), g.add_block());
                            (g.blocks[nph].term, g.blocks[db].term) =
                                (old, Terminator::Deopt { reason: r });
                            let (t_bb, e_bb) = if on_t { (db, nph) } else { (nph, db) };
                            let rc = resolve(&self.rep, cond);
                            g.blocks[p].term = Terminator::BranchIf {
                                cond: rc,
                                then_bb: t_bb,
                                then_args: vec![],
                                else_bb: e_bb,
                                else_args: vec![],
                            };
                            g.blocks[bb].term = Terminator::Jump {
                                target: sbb,
                                args: sargs,
                            };
                            self.stack[k].ph = Some(nph);
                            mark_outer(&mut self.stack, k, nph);
                            self.guards += 1;
                            self.changed = true;
                            sbb
                        })
                    }
                    Terminator::BranchIf { .. }
                    | Terminator::Return(_)
                    | Terminator::ReturnPair(..)
                    | Terminator::Deopt { .. } => None,
                };
                self.stack[k].prefix_bb = next.filter(|&t| {
                    self.stack[k].body.contains(t)
                        && t != self.stack[k].header
                        && self.preds[t.index()].iter().all(|&p| p == bb.index())
                });
            }
        }
        self.kids[bb]
            .clone()
            .into_iter()
            .for_each(|c| self.walk(g, c));
        tbl_undo(&mut self.env, undo);
        if let Some(f) = self.stack.pop_if(|f| f.header == bb) {
            tbl_undo(&mut self.env, f.undo);
        }
    }
}

fn elaborate(g: &mut PrimGraph, mode: u8) -> (bool, u32) {
    let mut changed = compact_cfg(g);
    let preds = collect_preds(g);
    let Ok(idom) = compute_idom(g, &preds) else {
        return (changed, 0);
    };
    let mut kids = SecondaryMap::<BlockId, Vec<BlockId>>::new();
    idom.iter()
        .enumerate()
        .filter(|&(b, &p)| b != p && p != usize::MAX)
        .for_each(|(b, &p)| kids[BlockId::new(p)].push(BlockId::new(b)));
    let mut loops = SecondaryMap::<BlockId, Option<EntitySet<BlockId>>>::new();
    if mode & LICM != 0 {
        for (bb, blk) in g.blocks.iter() {
            for (to, _) in blk.term.succs().into_iter().flatten() {
                if to == bb || strictly_dom(&idom, to.index(), bb.index()) {
                    let set = loops[to].get_or_insert_with(EntitySet::new);
                    natural_loop(to.index(), bb.index(), &preds)
                        .into_iter()
                        .for_each(|x| {
                            set.insert(BlockId::new(x));
                        });
                }
            }
        }
    }
    let mut def_b = SecondaryMap::new();
    for (bb, blk) in g.blocks.iter() {
        blk.params.iter().for_each(|&(v, _)| def_b[v] = Some(bb));
        blk.insts
            .iter()
            .filter_map(|&i| g.insts[i].result)
            .for_each(|(v, _)| def_b[v] = Some(bb));
    }
    let mut ctx = ElabCtx {
        mode,
        changed: false,
        guards: 0,
        cs: SecondaryMap::new(),
        rep: SecondaryMap::new(),
        def_b,
        env: OpTbl::new(),
        entry_tbl: OpTbl::new(),
        entry_prefix: Vec::new(),
        preds,
        kids,
        loops,
        stack: Vec::new(),
    };
    ctx.walk(g, g.entry);
    if !ctx.entry_prefix.is_empty() {
        ctx.entry_prefix.append(&mut g.blocks[g.entry].insts);
        g.blocks[g.entry].insts = ctx.entry_prefix;
    }
    if ctx.changed {
        apply_rep(g, &ctx.rep);
        changed = true;
    }
    (changed | compact_cfg(g), ctx.guards)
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
            for (to, args) in succs_mut(&mut blk.term).into_iter().flatten() {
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
    g.blocks
        .iter()
        .for_each(|(b, blk)| inc[b] = vec![Vec::new(); blk.params.len()]);
    g.blocks
        .values()
        .flat_map(|b| b.term.succs().into_iter().flatten())
        .for_each(|(to, args)| {
            args.iter()
                .enumerate()
                .for_each(|(k, &a)| inc[to][k].push(a));
        });
    inc
}

/// Pass (a): exact Python/IEEE-754 constant folding, `i64` identities, and branch folding.
pub fn const_fold(g: &mut PrimGraph) -> bool {
    elaborate(g, FOLD).0
}

/// Pass (c): hoist/deduplicate constants & params to entry and run dominator-scoped pure GVN.
pub fn gvn(g: &mut PrimGraph) -> bool {
    elaborate(g, GVN).0
}

/// Pass (d): hoist loop-invariant pure ops and unconditional entry-prefix `MayDeopt` guards.
pub fn licm(g: &mut PrimGraph) -> u32 {
    let mut total = 0;
    for _ in 0..8 {
        let (ch, h) = elaborate(g, LICM);
        total += h;
        if !ch {
            break;
        }
    }
    total
}

/// Pass (b): dead/invariant block-param pruning, trampoline jump threading, and block merging.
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
        let (mut lat, mut def_b) = (
            SecondaryMap::new(),
            SecondaryMap::<ValueId, Option<BlockId>>::new(),
        );
        g.value_types.keys().for_each(|v| lat[v] = Lat::Val(v));
        for (bb, blk) in g.blocks.iter() {
            blk.params
                .iter()
                .for_each(|&(v, _)| (lat[v], def_b[v]) = (Lat::Top, Some(bb)));
            blk.insts
                .iter()
                .filter_map(|&i| g.insts[i].result)
                .for_each(|(v, _)| def_b[v] = Some(bb));
        }
        let mut dirty = true;
        while dirty {
            dirty = false;
            for (bb, blk) in g.blocks.iter() {
                for (k, &(p, _)) in blk.params.iter().enumerate() {
                    let acc = inc[bb][k].iter().copied().filter(|&x| x != p).fold(
                        Lat::Top,
                        |a, x| match (a, lat[x]) {
                            (r, Lat::Top) => r,
                            (Lat::Top, y) => y,
                            (Lat::Val(u), Lat::Val(y)) if u == y => Lat::Val(u),
                            _ => Lat::Bot,
                        },
                    );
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
    g.blocks.iter().for_each(|(bb, blk)| {
        blk.params
            .iter()
            .enumerate()
            .for_each(|(k, &(v, _))| slot[v] = Some((bb, k)))
    });
    let (mut live, mut wl) = (EntitySet::new(), Vec::new());
    let mark = |v: ValueId, l: &mut EntitySet<ValueId>, wl: &mut Vec<ValueId>| {
        if slot[v].is_some() && l.insert(v) {
            wl.push(v);
        }
    };
    for blk in g.blocks.values() {
        blk.insts
            .iter()
            .flat_map(|&i| g.insts[i].op.uses())
            .chain(blk.term.direct_uses())
            .flatten()
            .for_each(|v| mark(v, &mut live, &mut wl));
    }
    while let Some(v) = wl.pop() {
        let (bb, k) = slot[v].expect("param");
        inc[bb][k].iter().for_each(|&a| mark(a, &mut live, &mut wl));
    }
    let mut keep = SecondaryMap::new();
    g.blocks.iter().for_each(|(bb, blk)| {
        keep[bb] = blk.params.iter().map(|&(v, _)| live.contains(v)).collect()
    });
    ch |= retain_params(g, &keep);
    loop {
        let mut step = false;
        for t in g.blocks.keys().collect::<Vec<_>>() {
            let Terminator::Jump { target, args } = g.blocks[t].term.clone() else {
                continue;
            };
            if t == g.entry || !g.blocks[t].insts.is_empty() || target == t {
                continue;
            }
            let tp: Vec<_> = g.blocks[t].params.iter().map(|&(v, _)| v).collect();
            let used_out = !tp.is_empty()
                && g.blocks.iter().any(|(bb, blk)| {
                    blk.insts
                        .iter()
                        .flat_map(|&i| g.insts[i].op.uses())
                        .chain(blk.term.direct_uses())
                        .flatten()
                        .any(|u| tp.contains(&u))
                        || blk.term.succs().into_iter().flatten().any(|(to, ea)| {
                            (bb != t || to != target) && ea.iter().any(|u| tp.contains(u))
                        })
                });
            if used_out {
                continue;
            }
            for (_, blk) in g.blocks.iter_mut().filter(|&(bb, _)| bb != t) {
                for (dst, ea) in succs_mut(&mut blk.term)
                    .into_iter()
                    .flatten()
                    .filter(|(d, _)| **d == t)
                {
                    *ea = args
                        .iter()
                        .map(|&a| tp.iter().position(|&p| p == a).map_or(a, |k| ea[k]))
                        .collect();
                    (*dst, step) = (target, true);
                }
            }
            if step {
                break;
            }
        }
        if !step {
            let preds = collect_preds(g);
            for pred in g.blocks.keys().collect::<Vec<_>>() {
                let Terminator::Jump { target: succ, args } = g.blocks[pred].term.clone() else {
                    continue;
                };
                if succ == pred || succ == g.entry || preds[succ.index()].len() != 1 {
                    continue;
                }
                let mut rep = RepMap::new();
                g.blocks[succ]
                    .params
                    .drain(..)
                    .zip(args)
                    .for_each(|((p, _), a)| rep[p] = Some(a));
                let si = std::mem::take(&mut g.blocks[succ].insts);
                let st =
                    std::mem::replace(&mut g.blocks[succ].term, Terminator::Deopt { reason: 0 });
                g.blocks[pred].insts.extend(si);
                g.blocks[pred].term = st;
                apply_rep(g, &rep);
                step = true;
                break;
            }
        }
        if !step {
            return ch | compact_cfg(g);
        }
        ch = true;
        compact_cfg(g);
    }
}

/// Pass (e): backward dead code elimination retaining all non-pure (`MayDeopt`+) instructions.
pub fn dce(g: &mut PrimGraph) -> bool {
    let mut def_i = SecondaryMap::<ValueId, Option<InstId>>::new();
    g.blocks
        .values()
        .flat_map(|b| &b.insts)
        .filter_map(|&i| Some((g.insts[i].result?.0, i)))
        .for_each(|(v, i)| def_i[v] = Some(i));
    let (mut live, mut wl) = (EntitySet::new(), Vec::new());
    let mark = |v: ValueId, l: &mut EntitySet<InstId>, wl: &mut Vec<InstId>| {
        if let Some(d) = def_i[v]
            && l.insert(d)
        {
            wl.push(d);
        }
    };
    for blk in g.blocks.values() {
        blk.insts
            .iter()
            .copied()
            .filter(|&i| !is_pure(g, g.insts[i].op) && live.insert(i))
            .for_each(|i| wl.push(i));
        blk.term
            .direct_uses()
            .into_iter()
            .flatten()
            .chain(
                blk.term
                    .succs()
                    .into_iter()
                    .flatten()
                    .flat_map(|(_, a)| a.iter().copied()),
            )
            .for_each(|v| mark(v, &mut live, &mut wl));
    }
    while let Some(i) = wl.pop() {
        g.insts[i]
            .op
            .uses()
            .into_iter()
            .flatten()
            .for_each(|v| mark(v, &mut live, &mut wl));
    }
    let mut ch = false;
    for blk in g.blocks.values_mut() {
        let n = blk.insts.len();
        blk.insts.retain(|&i| live.contains(i));
        ch |= blk.insts.len() != n;
    }
    ch
}

/// Run the fused Turboshaft/aegraph SSA reducer + CFG pruning + DCE to fixpoint.
pub fn optimize_graph(g: &mut PrimGraph) -> OptStats {
    debug_assert_eq!(verify_graph(g), Ok(()));
    let count = |g: &PrimGraph| g.blocks.values().map(|b| b.insts.len() as u32 + 1).sum();
    let (nodes_before, mut guards_hoisted_licm) = (count(g), 0u32);
    for _ in 0..8 {
        let (mut ch, h) = elaborate(g, FOLD | GVN | LICM);
        guards_hoisted_licm += h;
        ch |= prune_cfg(g) | dce(g);
        if !ch {
            break;
        }
    }
    compact_cfg(g);
    debug_assert_eq!(verify_graph(g), Ok(()));
    OptStats {
        nodes_before,
        nodes_after: count(g),
        guards_hoisted_licm,
    }
}
