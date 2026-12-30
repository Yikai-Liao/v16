// SPDX-License-Identifier: MIT
//! Fused flat-CFG dom-preorder reducer over a verified [`PrimGraph`].
// Ref: V8 Turboshaft (2025, v8/src/compiler/turboshaft/value-numbering-reducer.h) — flat-CFG single-pass reducer
// Ref: Cranelift aegraph (Fallin 2023-2025, cranelift/codegen/src/egraph/elaborate.rs & scoped_hash_map.rs) — dom-preorder scoped GVN + loop_stack LICM elaboration
// Ref: Cooper-Harvey-Kennedy (2001) — dominance & natural loops reused from verify.rs

use cranelift_entity::{EntityRef, EntitySet, SecondaryMap};
use stria::FlatMap;

use crate::algebra::{BinaryOp, CmpPred, eval_binary, eval_cast, eval_unary};
use crate::cfg_opt::{RepMap, apply_rep, compact_cfg, dce, is_pure, prune_cfg, resolve};
use crate::graph::{PrimGraph, Terminator};
use crate::op::{OpEffect, PrimOp};
use crate::rep::{BlockId, ConstVal, InstId, Val, ValType, ValueId};
use crate::verify::{collect_preds, compute_idom, verify_graph, visit_loop_blocks};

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

fn val_c(v: Val) -> ConstVal {
    match v {
        Val::I64(x) => ConstVal::I64(x),
        Val::F64(x) => ConstVal::f64(x),
        Val::Bool(b) => ConstVal::Bool(b),
    }
}

fn is_pure_in_ctx(g: &PrimGraph, cs: &SecondaryMap<ValueId, Option<ConstVal>>, op: PrimOp) -> bool {
    if is_pure(g, op) {
        return true;
    }
    let PrimOp::Binary { op: bop, lhs, rhs } = op else {
        return false;
    };
    match (g.value_types[lhs], bop, cs[rhs]) {
        (ValType::I64, BinaryOp::FloorDiv | BinaryOp::Mod, Some(ConstVal::I64(c))) => {
            c != 0 && c != -1
        }
        (ValType::I64, BinaryOp::Shr, Some(ConstVal::I64(c))) => (0..64).contains(&c),
        (
            ValType::F64,
            BinaryOp::Div | BinaryOp::FloorDiv | BinaryOp::Mod,
            Some(ConstVal::F64(c)),
        ) => f64::from_bits(c) != 0.0,
        _ => false,
    }
}

fn fold_eval(
    g: &PrimGraph,
    op: PrimOp,
    cs: &SecondaryMap<ValueId, Option<ConstVal>>,
) -> Option<Result<ConstVal, ValueId>> {
    let ic = |v| match cs[v] {
        Some(ConstVal::I64(n)) => Some(n),
        _ => None,
    };
    match op {
        PrimOp::Param { .. } | PrimOp::Constant { .. } | PrimOp::SafepointPoll {} => None,
        PrimOp::Unary { op, val } => eval_unary(op, cs[val]?.to_val()).map(|x| Ok(val_c(x))),
        PrimOp::Cast { to, val } => eval_cast(cs[val]?.to_val(), to).map(|x| Ok(val_c(x))),
        PrimOp::Binary { op, lhs, rhs } => {
            if let (Some(a), Some(b)) = (cs[lhs], cs[rhs]) {
                return eval_binary(op, a.to_val(), b.to_val()).map(|x| Ok(val_c(x)));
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
    /// Unconditional header-entry prefix block strictly before any exit branch or barrier;
    /// cleared on `SafepointPoll`, variant `MayDeopt`, `MayRunPython`, `MemWrite`, or non-guard exit.
    prefix_bb: Option<BlockId>,
    undo: Vec<PrimOp>,
}

struct ElabCtx {
    mode: u8,
    changed: bool,
    guards: u32,
    cs: SecondaryMap<ValueId, Option<ConstVal>>,
    rep: RepMap,
    def_b: SecondaryMap<ValueId, Option<BlockId>>,
    idom: SecondaryMap<BlockId, Option<BlockId>>,
    env: FlatMap<PrimOp, ValueId>,
    entry_tbl: FlatMap<PrimOp, ValueId>,
    entry_hoisted: EntitySet<InstId>,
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
    for outer in stack.iter_mut().take(k) {
        if outer.body.contains(h) {
            outer.body.insert(new_bb);
        }
    }
}

impl ElabCtx {
    fn dominates(&self, d: BlockId, mut u: BlockId) -> bool {
        while u != d {
            let Some(p) = self.idom[u] else {
                return false;
            };
            if p == u {
                return false;
            }
            u = p;
        }
        true
    }

    fn ph_idom_target(&self, k: usize) -> Option<BlockId> {
        let h = self.stack[k].header;
        self.stack[k].ph.or(self.idom[h])
    }

    fn inv_for(&self, k: usize, op: PrimOp) -> bool {
        let Some(ph_dom) = self.ph_idom_target(k) else {
            return false;
        };
        let body = &self.stack[k].body;
        op.uses()
            .into_iter()
            .flatten()
            .all(|u| self.def_b[u].is_some_and(|d| !body.contains(d) && self.dominates(d, ph_dom)))
    }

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
                for (t, _) in g.blocks[p].term.succs_mut().into_iter().flatten() {
                    if *t == h {
                        *t = ph;
                    }
                }
            }
            g.blocks[ph].term = Terminator::Jump { target: h, args };
            self.idom[ph] = self.idom[h];
            self.idom[h] = Some(ph);
            mark_outer(&mut self.stack, k, ph);
            ph
        };
        self.stack[k].ph = Some(ph);
        ph
    }

    fn visit_block(&mut self, g: &mut PrimGraph, bb: BlockId) -> Vec<PrimOp> {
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
            let mut op = g.insts[i].op.map_uses(|v| resolve(&self.rep, v));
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
                    if let Some(&prev) = self.entry_tbl.get(&op) {
                        (self.rep[v], self.changed) = (Some(prev), true);
                    } else {
                        self.entry_tbl.insert(op, v);
                        self.changed |= bb != g.entry;
                        self.def_b[v] = Some(g.entry);
                        self.entry_hoisted.insert(i);
                        self.entry_prefix.push(i);
                    }
                    continue;
                }
                if is_pure_in_ctx(g, &self.cs, op) {
                    let inserted = if self.mode & GVN != 0 {
                        if let Some(&prev) = self.env.get(&op) {
                            (self.rep[v], self.changed) = (Some(prev), true);
                            continue;
                        }
                        self.env.insert(op, v);
                        Some(op)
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
                        if let Some(tok) = inserted {
                            self.stack[k].undo.push(tok);
                        }
                        continue;
                    }
                    if let Some(tok) = inserted {
                        undo.push(tok);
                    }
                }
            }
            if !is_pure_in_ctx(g, &self.cs, op) && self.mode & LICM != 0 {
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
                    } if self.ph_idom_target(k).is_some_and(|ph_dom| {
                        self.def_b[resolve(&self.rep, cond)].is_some_and(|d| {
                            !self.stack[k].body.contains(d) && self.dominates(d, ph_dom)
                        })
                    }) =>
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
                            g.blocks[nph].term = old;
                            g.blocks[db].term = Terminator::Deopt { reason: r };
                            self.idom[nph] = Some(p);
                            self.idom[db] = Some(p);
                            let h = self.stack[k].header;
                            if self.idom[h] == Some(p) {
                                self.idom[h] = Some(nph);
                            }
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
                    | Terminator::ReturnTuple(_)
                    | Terminator::Deopt { .. } => None,
                };
                self.stack[k].prefix_bb = next.filter(|&t| {
                    self.stack[k].body.contains(t)
                        && t != self.stack[k].header
                        && self.preds[t.index()].iter().all(|&p| p == bb.index())
                });
            }
        }
        undo
    }
}

enum DomStep {
    Enter(BlockId),
    Exit(BlockId, Vec<PrimOp>),
}

fn elaborate(g: &mut PrimGraph, mode: u8) -> (bool, u32) {
    let mut changed = compact_cfg(g);
    let preds = collect_preds(g);
    let Ok(raw_idom) = compute_idom(g, &preds) else {
        return (changed, 0);
    };
    let mut idom = SecondaryMap::new();
    let mut kids = SecondaryMap::<BlockId, Vec<BlockId>>::new();
    for (b, &p) in raw_idom.iter().enumerate() {
        if p != usize::MAX {
            idom[BlockId::new(b)] = Some(BlockId::new(p));
            if b != p {
                kids[BlockId::new(p)].push(BlockId::new(b));
            }
        }
    }
    let mut loops = SecondaryMap::<BlockId, Option<EntitySet<BlockId>>>::new();
    if mode & LICM != 0 {
        visit_loop_blocks(g, &preds, &raw_idom, |header, node| {
            loops[header]
                .get_or_insert_with(EntitySet::new)
                .insert(node);
        });
    }
    let mut def_b = SecondaryMap::new();
    for (bb, blk) in g.blocks.iter() {
        for &(v, _) in &blk.params {
            def_b[v] = Some(bb);
        }
        for &i in &blk.insts {
            if let Some((v, _)) = g.insts[i].result {
                def_b[v] = Some(bb);
            }
        }
    }
    let mut ctx = ElabCtx {
        mode,
        changed: false,
        guards: 0,
        cs: SecondaryMap::new(),
        rep: RepMap::new(),
        def_b,
        idom,
        env: FlatMap::default(),
        entry_tbl: FlatMap::default(),
        entry_hoisted: EntitySet::new(),
        entry_prefix: Vec::new(),
        preds,
        kids,
        loops,
        stack: Vec::new(),
    };
    let mut dom_stack = vec![DomStep::Enter(g.entry)];
    while let Some(step) = dom_stack.pop() {
        match step {
            DomStep::Enter(bb) => {
                let undo = ctx.visit_block(g, bb);
                dom_stack.push(DomStep::Exit(bb, undo));
                for &c in ctx.kids[bb].iter().rev() {
                    dom_stack.push(DomStep::Enter(c));
                }
            }
            DomStep::Exit(bb, undo) => {
                for op in undo {
                    ctx.env.remove(&op);
                }
                if let Some(f) = ctx.stack.pop_if(|f| f.header == bb) {
                    for op in f.undo {
                        ctx.env.remove(&op);
                    }
                }
            }
        }
    }
    if !ctx.entry_prefix.is_empty() {
        let mut new_entry = ctx.entry_prefix;
        for &i in &g.blocks[g.entry].insts {
            if !ctx.entry_hoisted.contains(i) {
                new_entry.push(i);
            }
        }
        g.blocks[g.entry].insts = new_entry;
    }
    if ctx.changed {
        apply_rep(g, &ctx.rep);
        changed = true;
    }
    (changed | compact_cfg(g), ctx.guards)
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
    loop {
        let (ch, h) = elaborate(g, LICM);
        total += h;
        if !ch {
            return total;
        }
    }
}

/// Run the fused Turboshaft/aegraph SSA reducer + CFG pruning + DCE to monotone fixed point.
pub fn optimize_graph(g: &mut PrimGraph) -> OptStats {
    debug_assert_eq!(verify_graph(g), Ok(()));
    let count = |g: &PrimGraph| g.blocks.values().map(|b| b.insts.len() as u32 + 1).sum();
    let (nodes_before, mut guards_hoisted_licm) = (count(g), 0u32);
    loop {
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
