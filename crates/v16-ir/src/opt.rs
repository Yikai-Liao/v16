// SPDX-License-Identifier: MIT
//! Fused flat-CFG dom-preorder reducer over a verified [`PrimGraph`].
// Ref: V8 Turboshaft (2025, v8/src/compiler/turboshaft/value-numbering-reducer.h) — flat-CFG single-pass reducer
// Ref: Cranelift aegraph (Fallin 2023-2025, cranelift/codegen/src/egraph/elaborate.rs & scoped_hash_map.rs) — dom-preorder scoped GVN + loop_stack LICM elaboration
// Ref: Cooper-Harvey-Kennedy (2001) — dominance & natural loops reused from verify.rs

use cranelift_entity::{EntityRef, EntitySet, SecondaryMap};
use stria::FlatMap;

use crate::algebra::{
    BinaryOp, CmpPred, F64_I64_MAX_BITS, F64_I64_MIN_BITS, UnaryOp, eval_binary, eval_cast,
    eval_unary,
};
use crate::cfg_opt::{RepMap, apply_rep, compact_cfg, dce, is_pure, prune_cfg, resolve};
use crate::graph::{PrimGraph, Terminator};
use crate::op::{OpEffect, PrimOp};
use crate::rep::{BlockId, ConstVal, InstId, Val, ValType, ValueId};
use crate::stdlib_math::MathGuard;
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
        PrimOp::Param { .. }
        | PrimOp::Constant { .. }
        | PrimOp::Guard { .. }
        | PrimOp::SafepointPoll {} => None,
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
    hoist_diamonds: Vec<(BlockId, BlockId, ValueId, BlockId, BlockId)>,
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

    fn inv_for(&self, k: usize, op: PrimOp) -> bool {
        let Some(ph_dom) = self.stack[k].ph.or(self.idom[self.stack[k].header]) else {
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
            for outer in self.stack.iter_mut().take(k) {
                if outer.body.contains(h) {
                    outer.body.insert(ph);
                }
            }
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
            if self.mode & FOLD != 0
                && let PrimOp::Guard {
                    cond,
                    invert,
                    reason,
                } = op
                && let Some(ConstVal::Bool(b)) = self.cs[cond]
            {
                self.changed = true;
                if b != invert {
                    continue;
                }
                g.blocks[bb].term = Terminator::Deopt { reason };
                break;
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
            let next = match g.blocks[bb].term {
                Terminator::Jump { target, .. } => Some(target),
                Terminator::BranchIf { .. }
                | Terminator::Return(_)
                | Terminator::ReturnTuple(_)
                | Terminator::Deopt { .. } => None,
            };
            let branch = match &g.blocks[bb].term {
                Terminator::BranchIf {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } if then_args.is_empty() && else_args.is_empty() => {
                    Some((*cond, *then_bb, *else_bb))
                }
                Terminator::Jump { .. }
                | Terminator::BranchIf { .. }
                | Terminator::Return(_)
                | Terminator::ReturnTuple(_)
                | Terminator::Deopt { .. } => None,
            };
            for k in 0..self.stack.len() {
                if self.stack[k].prefix_bb != Some(bb) {
                    continue;
                }
                if let Some(t) = next {
                    let f = &mut self.stack[k];
                    f.prefix_bb = (f.body.contains(t)
                        && t != f.header
                        && self.preds[t.index()].iter().all(|&p| p == bb.index()))
                    .then_some(t);
                    continue;
                }
                self.stack[k].prefix_bb = None;
                let Some((cond, then_bb, else_bb)) = branch else {
                    continue;
                };
                let is_guard_diamond = {
                    let f = &self.stack[k];
                    let ph_dom = f.ph.or(self.idom[f.header]);
                    let cond_inv = ph_dom.is_some_and(|pd| {
                        self.def_b[cond]
                            .is_some_and(|d| !f.body.contains(d) && self.dominates(d, pd))
                    });
                    let then_is_deopt = matches!(&g.blocks[then_bb].term, Terminator::Deopt { .. });
                    let then_ok = match &g.blocks[then_bb].term {
                        Terminator::Jump { target, args } => {
                            *target == else_bb
                                && args.is_empty()
                                && !g.blocks[then_bb].insts.is_empty()
                        }
                        Terminator::Deopt { .. } => true,
                        Terminator::BranchIf { .. }
                        | Terminator::Return(_)
                        | Terminator::ReturnTuple(_) => false,
                    };
                    cond_inv
                        && (then_is_deopt || f.body.contains(then_bb))
                        && f.body.contains(else_bb)
                        && then_bb != f.header
                        && else_bb != f.header
                        && then_bb != else_bb
                        && self.preds[then_bb.index()] == [bb.index()]
                        && self.preds[else_bb.index()]
                            .iter()
                            .all(|&p| p == bb.index() || p == then_bb.index())
                        && g.blocks[then_bb].params.is_empty()
                        && g.blocks[else_bb].params.is_empty()
                        && then_ok
                        && g.blocks[then_bb].insts.iter().all(|&ti| {
                            matches!(g.insts[ti].op, PrimOp::Guard { .. })
                                && self.inv_for(k, g.insts[ti].op)
                        })
                };
                if is_guard_diamond {
                    let ph = self.get_ph(g, k);
                    self.hoist_diamonds.push((ph, bb, cond, then_bb, else_bb));
                }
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
        hoist_diamonds: Vec::new(),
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
    let mut spliced_ph = EntitySet::new();
    for (ph, bb, cond, then_bb, else_bb) in ctx.hoist_diamonds {
        if spliced_ph.contains(ph) {
            continue;
        }
        let cond_r = resolve(&ctx.rep, cond);
        let old_term = g.blocks[ph].term.clone();
        let then_is_jump = matches!(
            &g.blocks[then_bb].term,
            Terminator::Jump { target, args } if *target == else_bb && args.is_empty()
        );
        let then_is_deopt = matches!(&g.blocks[then_bb].term, Terminator::Deopt { .. });
        if !matches!(old_term, Terminator::Jump { .. })
            || (!then_is_jump && !then_is_deopt)
            || !matches!(
                &g.blocks[bb].term,
                Terminator::BranchIf {
                    then_bb: t,
                    else_bb: e,
                    ..
                } if *t == then_bb && *e == else_bb
            )
        {
            continue;
        }
        let ph_cont = g.add_block();
        g.set_term(ph_cont, old_term);
        g.set_term(
            ph,
            Terminator::BranchIf {
                cond: cond_r,
                then_bb,
                then_args: vec![],
                else_bb: ph_cont,
                else_args: vec![],
            },
        );
        if then_is_jump {
            g.set_term(
                then_bb,
                Terminator::Jump {
                    target: ph_cont,
                    args: vec![],
                },
            );
        }
        g.set_term(
            bb,
            Terminator::Jump {
                target: else_bb,
                args: vec![],
            },
        );
        spliced_ph.insert(ph);
        ctx.guards += 1;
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

fn guard_cmp(
    g: &mut PrimGraph,
    bb: BlockId,
    pred: CmpPred,
    lhs: ValueId,
    rhs: ConstVal,
    invert: bool,
) {
    let c = g.push(bb, PrimOp::Constant { val: rhs });
    let cond = g.compare(bb, pred, lhs, c);
    let gid = g.push_void(
        bb,
        PrimOp::Guard {
            cond,
            invert,
            reason: 1,
        },
    );
    g.record_domain_guard(gid);
}

fn guard_if(
    g: &mut PrimGraph,
    cur: &mut BlockId,
    take: (CmpPred, ValueId, ConstVal),
    chk: (CmpPred, ValueId, ConstVal),
) {
    let tc = g.push(*cur, PrimOp::Constant { val: take.2 });
    let cond = g.compare(*cur, take.0, take.1, tc);
    let (chk_bb, cont_bb) = (g.add_block(), g.add_block());
    let old = std::mem::replace(
        &mut g.blocks[*cur].term,
        Terminator::BranchIf {
            cond,
            then_bb: chk_bb,
            then_args: vec![],
            else_bb: cont_bb,
            else_args: vec![],
        },
    );
    guard_cmp(g, chk_bb, chk.0, chk.1, chk.2, false);
    g.set_term(
        chk_bb,
        Terminator::Jump {
            target: cont_bb,
            args: vec![],
        },
    );
    g.set_term(cont_bb, old);
    *cur = cont_bb;
}

enum GuardPlan {
    Cmp(CmpPred, ValueId, ConstVal, bool),
    Cmp2([(CmpPred, ValueId, ConstVal, bool); 2]),
    AbsCmp(CmpPred, ValueId, ConstVal, bool),
    If {
        abs: bool,
        val: ValueId,
        take: (CmpPred, ConstVal),
        chk: (CmpPred, ConstVal),
    },
    IntDiv(ValueId, ValueId),
}

fn guard_plan(g: &PrimGraph, op: PrimOp) -> Option<GuardPlan> {
    use {
        BinaryOp as B, CmpPred as C, ConstVal as K, GuardPlan as P, MathGuard as M, UnaryOp as U,
        ValType as T,
    };
    let inf = K::f64(f64::INFINITY);
    match op {
        PrimOp::Unary {
            op: U::Math(m),
            val,
        } => match m.guard() {
            M::None => None,
            M::NonNeg => Some(P::Cmp(C::Lt, val, K::f64(0.0), true)),
            M::Pos => Some(P::Cmp(C::Le, val, K::f64(0.0), true)),
            M::GeOne => Some(P::Cmp(C::Lt, val, K::f64(1.0), true)),
            M::GtNegOne => Some(P::Cmp(C::Le, val, K::f64(-1.0), true)),
            M::Finite => Some(P::AbsCmp(C::Eq, val, inf, true)),
            M::Unit => Some(P::AbsCmp(C::Gt, val, K::f64(1.0), true)),
            M::OpenUnit => Some(P::AbsCmp(C::Ge, val, K::f64(1.0), true)),
            M::ExpMax(b) => Some(P::If {
                abs: false,
                val,
                take: (C::Gt, K::F64(b)),
                chk: (C::Eq, inf),
            }),
            M::AbsExpMax(b) => Some(P::If {
                abs: true,
                val,
                take: (C::Gt, K::F64(b)),
                chk: (C::Eq, inf),
            }),
        },
        PrimOp::Binary { op, lhs, rhs } => match (g.value_types[lhs], op) {
            (T::F64, B::Div | B::FloorDiv | B::Mod) => Some(P::Cmp(C::Ne, rhs, K::f64(0.0), false)),
            (T::I64, B::FloorDiv | B::Mod) => Some(P::IntDiv(lhs, rhs)),
            (T::I64, B::Shl) => Some(P::Cmp2([
                (C::Ge, rhs, K::I64(0), false),
                (C::Lt, rhs, K::I64(64), false),
            ])),
            (T::I64, B::Shr) => Some(P::Cmp(C::Ge, rhs, K::I64(0), false)),
            _ => None,
        },
        PrimOp::Cast { to: T::I64, val } if g.value_types[val] == T::F64 => Some(P::Cmp2([
            (C::Ge, val, K::F64(F64_I64_MIN_BITS), false),
            (C::Lt, val, K::F64(F64_I64_MAX_BITS), false),
        ])),
        PrimOp::Param { .. }
        | PrimOp::Constant { .. }
        | PrimOp::Unary { .. }
        | PrimOp::Compare { .. }
        | PrimOp::Cast { .. }
        | PrimOp::Guard { .. }
        | PrimOp::SafepointPoll { .. } => None,
    }
}

pub(crate) fn has_domain_guard_op(g: &PrimGraph) -> bool {
    g.blocks
        .values()
        .flat_map(|blk| blk.insts.iter())
        .any(|&iid| guard_plan(g, g.insts[iid].op).is_some())
}

fn drop_domain_guards(g: &mut PrimGraph) {
    let old = g.take_domain_guards();
    if old.is_empty() {
        return;
    }
    let mut dropped = EntitySet::<InstId>::new();
    for iid in old {
        if matches!(g.insts.get(iid).map(|i| i.op), Some(PrimOp::Guard { .. })) {
            dropped.insert(iid);
        }
    }
    if dropped.is_empty() {
        return;
    }
    for blk in g.blocks.values_mut() {
        blk.insts.retain(|&iid| !dropped.contains(iid));
    }
    prune_cfg(g);
    let mut folded = false;
    for blk in g.blocks.values_mut() {
        if let Terminator::BranchIf {
            then_bb,
            then_args,
            else_bb,
            else_args,
            ..
        } = &blk.term
            && then_bb == else_bb
            && then_args == else_args
        {
            blk.term = Terminator::Jump {
                target: *then_bb,
                args: then_args.clone(),
            };
            folded = true;
        }
    }
    if folded {
        prune_cfg(g);
    }
}

fn lower_domain_guards_impl(g: &mut PrimGraph) {
    use {CmpPred as C, ConstVal as K, GuardPlan as P, UnaryOp as U};
    drop_domain_guards(g);
    let mut const_i64: Option<SecondaryMap<ValueId, Option<i64>>> = None;
    let orig_blocks = g.blocks.len();
    for b_idx in 0..orig_blocks {
        let bb = BlockId::new(b_idx);
        if !g.blocks[bb]
            .insts
            .iter()
            .any(|&iid| guard_plan(g, g.insts[iid].op).is_some())
        {
            continue;
        }
        let orig = std::mem::take(&mut g.blocks[bb].insts);
        let mut cur = bb;
        for &iid in &orig {
            if let Some(plan) = guard_plan(g, g.insts[iid].op) {
                match plan {
                    P::Cmp(p, v, k, inv) => guard_cmp(g, cur, p, v, k, inv),
                    P::Cmp2(cs) => {
                        for (p, v, k, inv) in cs {
                            guard_cmp(g, cur, p, v, k, inv);
                        }
                    }
                    P::AbsCmp(p, v, k, inv) => {
                        let x = g.unary(cur, U::Abs, v);
                        guard_cmp(g, cur, p, x, k, inv);
                    }
                    P::If {
                        abs,
                        val,
                        take,
                        chk,
                    } => {
                        let x = if abs { g.unary(cur, U::Abs, val) } else { val };
                        guard_if(g, &mut cur, (take.0, x, take.1), (chk.0, x, chk.1));
                    }
                    P::IntDiv(lhs, rhs) => {
                        let tbl = const_i64.get_or_insert_with(|| {
                            let mut m = SecondaryMap::<ValueId, Option<i64>>::new();
                            let mut scan = |insts: &[_]| {
                                for &ci in insts {
                                    if let (PrimOp::Constant { val: K::I64(c) }, Some((v, _))) =
                                        (g.insts[ci].op, g.insts[ci].result)
                                    {
                                        m[v] = Some(c);
                                    }
                                }
                            };
                            for blk in g.blocks.values() {
                                scan(&blk.insts);
                            }
                            // `bb` is detached into `orig`; scan it so later literals stay visible.
                            scan(&orig);
                            m
                        });
                        guard_cmp(g, cur, C::Ne, rhs, K::I64(0), false);
                        if !tbl[rhs].is_some_and(|c| c != -1) {
                            let (take, chk) =
                                ((C::Eq, rhs, K::I64(-1)), (C::Ne, lhs, K::I64(i64::MIN)));
                            guard_if(g, &mut cur, take, chk);
                        }
                    }
                }
            }
            g.blocks[cur].insts.push(iid);
        }
    }
}

/// Lower Python domain guards (math, div/rem, shifts, `f64->i64`) once into inline `PrimOp::Guard`.
pub fn lower_domain_guards(g: &mut PrimGraph) {
    if g.domain_guards_lowered() {
        return;
    }
    lower_domain_guards_impl(g);
    g.seal_domain_guards();
}

/// Run the fused Turboshaft/aegraph SSA reducer + CFG pruning + DCE to monotone fixed point.
pub fn optimize_graph(g: &mut PrimGraph) -> OptStats {
    debug_assert_eq!(verify_graph(g), Ok(()));
    let count = |g: &PrimGraph| g.blocks.values().map(|b| b.insts.len() as u32 + 1).sum();
    let (nodes_before, mut guards_hoisted_licm) = (count(g), 0u32);
    if !g.domain_guards_lowered() {
        const_fold(g);
        lower_domain_guards_impl(g);
    }
    loop {
        let (mut ch, h) = elaborate(g, FOLD | GVN | LICM);
        guards_hoisted_licm += h;
        ch |= prune_cfg(g) | dce(g);
        if !ch {
            break;
        }
    }
    compact_cfg(g);
    g.seal_domain_guards();
    debug_assert_eq!(verify_graph(g), Ok(()));
    OptStats {
        nodes_before,
        nodes_after: count(g),
        guards_hoisted_licm,
    }
}
