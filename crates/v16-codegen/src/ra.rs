// SPDX-License-Identifier: MIT
//! Architecture-independent `regalloc2` adapter, fusion, layout, and checker.
// Ref: Cranelift regalloc2 (bytecodealliance/regalloc2, Ion + Checker) — direct-reg lowering, Operand::reg_def_at_start deopt non-aliasing, and symbolic verification
// Ref: Cranelift/LLVM critical-edge splitting — trampoline blocks elided when regalloc2 inserts zero parallel-move edits

use regalloc2::{
    Block, Edit, Function, Inst, InstOrEdit, InstRange, Operand, Output, PReg, PRegSet, RegClass,
    RegallocOptions, VReg,
};
use v16_ir::{
    BinaryOp, BlockId, CmpPred, ConstVal, EntityRef, PrimGraph, PrimOp, Terminator, ValType,
    ValueId,
};

use crate::isa::{CodegenError, TargetIsa};

/// Fused compare metadata attached to [`RaInst::Branch`].
#[derive(Clone, Copy)]
pub struct BranchCmp {
    pub pred: CmpPred,
    pub op_ty: ValType,
    pub node: u32,
    pub imm: Option<i64>,
}

/// Register-allocated instruction paired with the operand representation type needed by emitters.
#[derive(Clone, Copy)]
pub enum RaInst {
    Op {
        op: PrimOp,
        op_ty: ValType,
        node: u32,
        imm: Option<i64>,
    },
    Jump(usize),
    Branch {
        cmp: Option<BranchCmp>,
        then_bb: usize,
        else_bb: usize,
    },
    Guard {
        cmp: Option<BranchCmp>,
        invert: bool,
        node: u32,
    },
    Return,
    Deopt,
}

impl RaInst {
    pub(crate) fn node(self) -> Option<u32> {
        if let Self::Op { node, .. }
        | Self::Guard { node, .. }
        | Self::Branch {
            cmp: Some(BranchCmp { node, .. }),
            ..
        } = self
        {
            Some(node)
        } else {
            None
        }
    }
}

/// Fallthrough-aware branch emission plan shared by all backends.
pub(crate) enum BranchPlan {
    Fallthrough,
    Jump(usize),
    Then {
        target: usize,
        fallback: Option<usize>,
    },
    Else {
        target: usize,
    },
}

struct RaBlock {
    range: InstRange,
    succs: Vec<Block>,
    preds: Vec<Block>,
    params: Vec<VReg>,
    edge_args: Vec<Vec<VReg>>,
}

/// Architecture-independent `regalloc2::Function` lowered from a verified [`PrimGraph`].
pub struct RaFunc {
    pub(crate) insts: Vec<RaInst>,
    pub(crate) needs_rt: bool,
    operands: Vec<Vec<Operand>>,
    clobbers: Vec<PRegSet>,
    blocks: Vec<RaBlock>,
    num_vregs: usize,
}

fn reg_class(ty: ValType) -> RegClass {
    match ty {
        ValType::F64 => RegClass::Float,
        ValType::I64 | ValType::Bool => RegClass::Int,
    }
}

pub(crate) fn preg_set(class: RegClass, regs: &[u8]) -> PRegSet {
    let mut set = PRegSet::empty();
    for &r in regs {
        set.add(PReg::new(usize::from(r), class));
    }
    set
}

pub(crate) fn preg_sets(ints: &[u8], floats: &[u8]) -> PRegSet {
    let mut set = preg_set(RegClass::Int, ints);
    set.union_from(preg_set(RegClass::Float, floats));
    set
}

pub(crate) fn flip_pred(pred: CmpPred) -> CmpPred {
    match pred {
        CmpPred::Eq | CmpPred::Ne => pred,
        CmpPred::Lt => CmpPred::Gt,
        CmpPred::Le => CmpPred::Ge,
        CmpPred::Gt => CmpPred::Lt,
        CmpPred::Ge => CmpPred::Le,
    }
}

pub(crate) fn invert_pred(pred: CmpPred) -> CmpPred {
    match pred {
        CmpPred::Eq => CmpPred::Ne,
        CmpPred::Ne => CmpPred::Eq,
        CmpPred::Lt => CmpPred::Ge,
        CmpPred::Le => CmpPred::Gt,
        CmpPred::Gt => CmpPred::Le,
        CmpPred::Ge => CmpPred::Lt,
    }
}

pub(crate) fn branch_plan(
    redir: &[usize],
    then_bb: usize,
    else_bb: usize,
    next_bb: Option<usize>,
) -> BranchPlan {
    let (t, e) = (redir[then_bb], redir[else_bb]);
    if t == e {
        return if Some(t) == next_bb {
            BranchPlan::Fallthrough
        } else {
            BranchPlan::Jump(t)
        };
    }
    if Some(t) == next_bb {
        BranchPlan::Else { target: e }
    } else {
        BranchPlan::Then {
            target: t,
            fallback: (Some(e) != next_bb).then_some(e),
        }
    }
}

fn op_operand_type(graph: &PrimGraph, op: PrimOp, res: Option<(ValueId, ValType)>) -> ValType {
    op.uses()[0]
        .map(|u| graph.value_types[u])
        .unwrap_or_else(|| res.map_or(ValType::I64, |(_, ty)| ty))
}

fn fold_i64_imm<I: TargetIsa>(
    op: PrimOp,
    op_ty: ValType,
    consts: &[Option<i64>],
) -> (Option<ValueId>, Option<ValueId>, Option<i64>, bool) {
    let [u0, u1] = op.uses();
    if op_ty != ValType::I64 {
        return (u0, u1, None, false);
    }
    let comm = match op {
        PrimOp::Binary {
            op: BinaryOp::Add, ..
        } => true,
        PrimOp::Binary {
            op: BinaryOp::Sub, ..
        } => false,
        PrimOp::Compare { .. } => true,
        PrimOp::Binary { .. }
        | PrimOp::Param { .. }
        | PrimOp::Constant { .. }
        | PrimOp::Unary { .. }
        | PrimOp::Cast { .. }
        | PrimOp::Guard { .. }
        | PrimOp::SafepointPoll { .. } => return (u0, u1, None, false),
    };
    let fit = |v: Option<ValueId>| {
        v.and_then(|x| consts[x.index()])
            .filter(|&c| I::fits_alu_imm(c))
    };
    if let Some(c) = fit(u1) {
        return (u0, None, Some(c), false);
    }
    if comm && let Some(c) = fit(u0) {
        return (u1, None, Some(c), true);
    }
    (u0, u1, None, false)
}

fn make_fused_cmp<I: TargetIsa>(
    graph: &PrimGraph,
    cmp_iid: v16_ir::InstId,
    uses: &[usize],
    consts: &[Option<i64>],
    vr: impl Fn(ValueId) -> VReg,
) -> Option<(BranchCmp, Vec<Operand>)> {
    let ci = &graph.insts[cmp_iid];
    let PrimOp::Compare { pred, .. } = ci.op else {
        return None;
    };
    let (cond, ValType::Bool) = ci.result? else {
        return None;
    };
    if uses[cond.index()] != 1 {
        return None;
    }
    let op_ty = op_operand_type(graph, ci.op, ci.result);
    let (u0, u1, imm, flipped) = fold_i64_imm::<I>(ci.op, op_ty, consts);
    let pred = if flipped { flip_pred(pred) } else { pred };
    let ops = [u0, u1]
        .into_iter()
        .flatten()
        .map(|u| Operand::reg_use(vr(u)))
        .collect();
    Some((
        BranchCmp {
            pred,
            op_ty,
            node: cmp_iid.as_u32(),
            imm,
        },
        ops,
    ))
}

impl RaFunc {
    fn from_graph<I: TargetIsa>(graph: &PrimGraph) -> Self {
        let (nb, nv) = (graph.blocks.len(), graph.value_types.len());
        let vr = |v: ValueId| VReg::new(v.index(), reg_class(graph.value_types[v]));
        let (fp0, fp1) = I::fp_call_regs();
        let call_clobbers = I::call_clobbers();

        let (mut consts, mut uses, mut raw_preds) =
            (vec![None; nv], vec![0usize; nv], vec![0usize; nb]);
        let mut needs_rt = false;
        for blk in graph.blocks.values() {
            for &iid in &blk.insts {
                let inst = &graph.insts[iid];
                if let (
                    PrimOp::Constant {
                        val: ConstVal::I64(c),
                    },
                    Some((dst, _)),
                ) = (inst.op, inst.result)
                {
                    consts[dst.index()] = Some(c);
                }
                for u in inst.op.uses().into_iter().flatten() {
                    uses[u.index()] += 1;
                }
                let op_ty = op_operand_type(graph, inst.op, inst.result);
                needs_rt |=
                    matches!(inst.op, PrimOp::SafepointPoll {}) || I::calls_runtime(inst.op, op_ty);
            }
        }
        for blk in graph.blocks.values() {
            for &u in blk.term.direct_uses() {
                uses[u.index()] += 1;
            }
            for (tgt, args) in blk.term.succs().into_iter().flatten() {
                raw_preds[tgt.index()] += 1;
                for &a in args {
                    uses[a.index()] += 1;
                }
            }
        }
        let mut rem_uses = uses.clone();
        for blk in graph.blocks.values() {
            for &iid in &blk.insts {
                let inst = &graph.insts[iid];
                let op_ty = op_operand_type(graph, inst.op, inst.result);
                let (_, _, imm, flipped) = fold_i64_imm::<I>(inst.op, op_ty, &consts);
                if imm.is_some()
                    && let Some(d) = inst.op.uses()[usize::from(!flipped)]
                {
                    rem_uses[d.index()] -= 1;
                }
            }
        }

        let (mut insts, mut operands, mut clobbers) = (Vec::new(), Vec::new(), Vec::new());
        let mut blocks: Vec<RaBlock> = graph
            .blocks
            .values()
            .map(|blk| RaBlock {
                range: InstRange::new(Inst::new(0), Inst::new(0)),
                succs: Vec::new(),
                preds: Vec::new(),
                params: blk.params.iter().map(|&(v, _)| vr(v)).collect(),
                edge_args: Vec::new(),
            })
            .collect();
        let mut trampolines: Vec<(usize, Vec<VReg>)> = Vec::new();
        let mut push = |insts: &mut Vec<RaInst>, ri: RaInst, ops: Vec<Operand>, clob: PRegSet| {
            insts.push(ri);
            operands.push(ops);
            clobbers.push(clob);
        };

        for (bid, blk) in graph.blocks.iter() {
            let (bi, start) = (bid.index(), insts.len());
            let fused_cmp = match (&blk.term, blk.insts.last()) {
                (Terminator::BranchIf { cond, .. }, Some(&iid)) => {
                    graph.insts[iid].result == Some((*cond, ValType::Bool))
                        && matches!(graph.insts[iid].op, PrimOp::Compare { .. })
                        && uses[cond.index()] == 1
                }
                _ => false,
            };
            let end = blk.insts.len() - usize::from(fused_cmp);
            let mut idx = 0;
            while idx < end {
                let iid = blk.insts[idx];
                let inst = &graph.insts[iid];
                let op = inst.op;
                if let Some(&gid) = blk.insts[..end].get(idx + 1)
                    && let PrimOp::Guard {
                        cond: gc, invert, ..
                    } = graph.insts[gid].op
                    && inst.result == Some((gc, ValType::Bool))
                    && let Some((bc, ops)) = make_fused_cmp::<I>(graph, iid, &uses, &consts, vr)
                {
                    let guard = RaInst::Guard {
                        cmp: Some(bc),
                        invert,
                        node: iid.as_u32(),
                    };
                    push(&mut insts, guard, ops, PRegSet::empty());
                    idx += 2;
                    continue;
                }
                idx += 1;
                if let PrimOp::Guard { cond, invert, .. } = op {
                    let guard = RaInst::Guard {
                        cmp: None,
                        invert,
                        node: iid.as_u32(),
                    };
                    push(
                        &mut insts,
                        guard,
                        vec![Operand::reg_use(vr(cond))],
                        PRegSet::empty(),
                    );
                    continue;
                }
                if matches!(op, PrimOp::Constant { .. })
                    && inst.result.is_some_and(|(d, _)| rem_uses[d.index()] == 0)
                {
                    continue;
                }
                let op_ty = op_operand_type(graph, op, inst.result);
                let calls = I::calls_runtime(op, op_ty);
                let [r0, r1] = op.uses();
                let (u0, u1, imm, flipped) = if calls {
                    (r0, r1, None, false)
                } else {
                    fold_i64_imm::<I>(op, op_ty, &consts)
                };
                let op = if flipped && let PrimOp::Compare { pred, lhs, rhs } = op {
                    PrimOp::Compare {
                        pred: flip_pred(pred),
                        lhs,
                        rhs,
                    }
                } else {
                    op
                };
                let (f_def, f_uses, op_clob) = if calls {
                    (Some(fp0), [Some(fp0), Some(fp1)], call_clobbers)
                } else {
                    I::fixed_op_regs(op, op_ty)
                };
                let pure = op.is_pure_for_operands(op_ty);
                let mut ops = Vec::with_capacity(3);
                if let Some((dst, dst_ty)) = inst.result {
                    // Soundness: MayDeopt ops without a fixed def use Early defs so trapping ALU
                    // never overwrites an input register needed on deopt edges.
                    let reuse = !I::THREE_ADDR
                        && pure
                        && f_def.is_none()
                        && u0.is_some_and(|u| reg_class(graph.value_types[u]) == reg_class(dst_ty));
                    ops.push(if let Some(p) = f_def {
                        Operand::reg_fixed_def(vr(dst), p)
                    } else if !pure {
                        Operand::reg_def_at_start(vr(dst))
                    } else if reuse {
                        Operand::reg_reuse_def(vr(dst), 1)
                    } else {
                        Operand::reg_def(vr(dst))
                    });
                }
                for (idx, u) in [u0, u1].into_iter().flatten().enumerate() {
                    ops.push(f_uses[idx].map_or_else(
                        || Operand::reg_use(vr(u)),
                        |p| Operand::reg_fixed_use(vr(u), p),
                    ));
                }
                push(
                    &mut insts,
                    RaInst::Op {
                        op,
                        op_ty,
                        node: iid.as_u32(),
                        imm,
                    },
                    ops,
                    op_clob,
                );
            }
            let (term_inst, term_ops) = match &blk.term {
                Terminator::Jump { target, args } => {
                    let ti = target.index();
                    blocks[bi].succs.push(Block::new(ti));
                    blocks[bi]
                        .edge_args
                        .push(args.iter().copied().map(vr).collect());
                    (RaInst::Jump(ti), Vec::new())
                }
                Terminator::BranchIf {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => {
                    let dup = then_bb == else_bb;
                    let mut map_edge = |tgt: BlockId, args: &[ValueId]| {
                        let ti = tgt.index();
                        let vargs: Vec<VReg> = args.iter().copied().map(vr).collect();
                        if raw_preds[ti] > 1 || dup {
                            let tid = nb + trampolines.len();
                            trampolines.push((ti, vargs));
                            (tid, Vec::new())
                        } else {
                            (ti, vargs)
                        }
                    };
                    let (t_id, t_args) = map_edge(*then_bb, then_args);
                    let (e_id, e_args) = map_edge(*else_bb, else_args);
                    blocks[bi]
                        .succs
                        .extend([Block::new(t_id), Block::new(e_id)]);
                    blocks[bi].edge_args.extend([t_args, e_args]);
                    let (cmp, ops) = if fused_cmp
                        && let Some(&cmp_iid) = blk.insts.last()
                        && let Some((bc, ops)) =
                            make_fused_cmp::<I>(graph, cmp_iid, &uses, &consts, vr)
                    {
                        (Some(bc), ops)
                    } else {
                        (None, vec![Operand::reg_use(vr(*cond))])
                    };
                    (
                        RaInst::Branch {
                            cmp,
                            then_bb: t_id,
                            else_bb: e_id,
                        },
                        ops,
                    )
                }
                Terminator::Return(v) => (RaInst::Return, vec![Operand::reg_use(vr(*v))]),
                Terminator::ReturnTuple(vs) => (
                    RaInst::Return,
                    vs.iter().map(|&v| Operand::any_use(vr(v))).collect(),
                ),
                Terminator::Deopt { .. } => (RaInst::Deopt, Vec::new()),
            };
            push(&mut insts, term_inst, term_ops, PRegSet::empty());
            blocks[bi].range = InstRange::new(Inst::new(start), Inst::new(insts.len()));
        }

        for (target, args) in trampolines {
            let start = insts.len();
            push(
                &mut insts,
                RaInst::Jump(target),
                Vec::new(),
                PRegSet::empty(),
            );
            blocks.push(RaBlock {
                range: InstRange::new(Inst::new(start), Inst::new(insts.len())),
                succs: vec![Block::new(target)],
                preds: Vec::new(),
                params: Vec::new(),
                edge_args: vec![args],
            });
        }
        // Order ALL blocks (incl. split trampolines) in RPO so `regalloc2` loop depths are
        // exact and `Checker` never poisons an unvisited block's `Top` into `Allocations({})`.
        let n_all = blocks.len();
        let (mut vis, mut rpo) = (vec![false; n_all], Vec::with_capacity(n_all));
        let mut stack = vec![(graph.entry.index(), false)];
        while let Some((b, post)) = stack.pop() {
            if post {
                rpo.push(b);
            } else if !vis[b] {
                vis[b] = true;
                stack.push((b, true));
                for &s in &blocks[b].succs {
                    if !vis[s.index()] {
                        stack.push((s.index(), false));
                    }
                }
            }
        }
        rpo.reverse();
        let mut b_map = vec![0usize; n_all];
        for (ni, &oi) in rpo.iter().enumerate() {
            b_map[oi] = ni;
        }
        let (mut ri_out, mut op_out, mut cl_out) = (Vec::new(), Vec::new(), Vec::new());
        let mut bl_out = Vec::with_capacity(rpo.len());
        for &oi in &rpo {
            let blk = &blocks[oi];
            let start = ri_out.len();
            for i in blk.range.iter().map(Inst::index) {
                let mut ri = insts[i];
                if let RaInst::Jump(t) = &mut ri {
                    *t = b_map[*t];
                } else if let RaInst::Branch {
                    then_bb, else_bb, ..
                } = &mut ri
                {
                    *then_bb = b_map[*then_bb];
                    *else_bb = b_map[*else_bb];
                }
                ri_out.push(ri);
                op_out.push(std::mem::take(&mut operands[i]));
                cl_out.push(clobbers[i]);
            }
            bl_out.push(RaBlock {
                range: InstRange::new(Inst::new(start), Inst::new(ri_out.len())),
                succs: blk
                    .succs
                    .iter()
                    .map(|s| Block::new(b_map[s.index()]))
                    .collect(),
                preds: Vec::new(),
                params: blk.params.clone(),
                edge_args: blk.edge_args.clone(),
            });
        }
        for b in 0..bl_out.len() {
            for s in bl_out[b].succs.clone() {
                bl_out[s.index()].preds.push(Block::new(b));
            }
        }
        Self {
            insts: ri_out,
            needs_rt,
            operands: op_out,
            clobbers: cl_out,
            blocks: bl_out,
            num_vregs: nv,
        }
    }
}

impl Function for RaFunc {
    fn num_insts(&self) -> usize {
        self.insts.len()
    }
    fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
    fn entry_block(&self) -> Block {
        Block::new(0)
    }
    fn block_insns(&self, b: Block) -> InstRange {
        self.blocks[b.index()].range
    }
    fn block_succs(&self, b: Block) -> &[Block] {
        &self.blocks[b.index()].succs
    }
    fn block_preds(&self, b: Block) -> &[Block] {
        &self.blocks[b.index()].preds
    }
    fn block_params(&self, b: Block) -> &[VReg] {
        &self.blocks[b.index()].params
    }
    fn is_ret(&self, i: Inst) -> bool {
        matches!(self.insts[i.index()], RaInst::Return | RaInst::Deopt)
    }
    fn is_branch(&self, i: Inst) -> bool {
        matches!(
            self.insts[i.index()],
            RaInst::Jump(_) | RaInst::Branch { .. }
        )
    }
    fn branch_blockparams(&self, b: Block, _: Inst, succ_idx: usize) -> &[VReg] {
        &self.blocks[b.index()].edge_args[succ_idx]
    }
    fn inst_operands(&self, i: Inst) -> &[Operand] {
        &self.operands[i.index()]
    }
    fn inst_clobbers(&self, i: Inst) -> PRegSet {
        self.clobbers[i.index()]
    }
    fn num_vregs(&self) -> usize {
        self.num_vregs
    }
    fn spillslot_size(&self, _: RegClass) -> usize {
        1
    }
}

/// Skip 0-edit jump-only blocks (keeping entry and one representative per pure-jump cycle)
/// in O(N) time and return `(redirect, next_emitted)` where every target satisfies `redir[r] == r`.
pub(crate) fn compute_layout(func: &RaFunc, out: &Output) -> (Vec<usize>, Vec<Option<usize>>) {
    let nb = func.num_blocks();
    let single_jmp = |bi: usize| {
        if bi == 0 {
            return None;
        }
        let mut it = out.block_insts_and_edits(func, Block::new(bi));
        if let (Some(InstOrEdit::Inst(i)), None) = (it.next(), it.next())
            && let RaInst::Jump(tgt) = func.insts[i.index()]
        {
            Some(tgt)
        } else {
            None
        }
    };
    let (mut redir, mut state, mut path) = ((0..nb).collect::<Vec<_>>(), vec![0u8; nb], Vec::new());
    for bi in 0..nb {
        if state[bi] != 0 {
            continue;
        }
        let mut cur = bi;
        let rep = loop {
            if state[cur] == 2 {
                break redir[cur];
            }
            if state[cur] == 1 {
                break cur;
            }
            let Some(nxt) = single_jmp(cur) else {
                redir[cur] = cur;
                state[cur] = 2;
                break cur;
            };
            state[cur] = 1;
            path.push(cur);
            cur = nxt;
        };
        for x in path.drain(..) {
            redir[x] = rep;
            state[x] = 2;
        }
    }
    debug_assert!(redir.iter().all(|&r| redir[r] == r));
    let (mut next_bb, mut cur) = (vec![None; nb], None);
    for bi in (0..nb).rev() {
        next_bb[bi] = cur;
        if redir[bi] == bi {
            cur = Some(bi);
        }
    }
    (redir, next_bb)
}

/// Count spill stores in `out.edits` plus distinct stack slots appearing only in `out.allocs`.
pub(crate) fn count_spilled_vregs(out: &Output) -> u32 {
    let mut edit_slots = std::collections::BTreeSet::new();
    let edit_spills = out
        .edits
        .iter()
        .filter(|&&(_, Edit::Move { from, to })| {
            !from.is_stack()
                && to.as_stack().is_some_and(|s| {
                    edit_slots.insert(s.index());
                    true
                })
        })
        .count();
    let direct_slots: std::collections::BTreeSet<_> = out
        .allocs
        .iter()
        .filter_map(|a| a.as_stack().map(|s| s.index()))
        .filter(|i| !edit_slots.contains(i))
        .collect();
    (edit_spills + direct_slots.len()) as u32
}

pub(crate) fn used_callee_saves(
    out: &Output,
    class: RegClass,
    ids: &[u8],
    pin: Option<u8>,
) -> Vec<u8> {
    let mut used: std::collections::BTreeSet<u8> = pin.into_iter().collect();
    let edits = out
        .edits
        .iter()
        .flat_map(|(_, Edit::Move { from, to })| [*from, *to]);
    for a in out.allocs.iter().copied().chain(edits) {
        if let Some(p) = a.as_reg()
            && p.class() == class
            && ids.contains(&(p.hw_enc() as u8))
        {
            used.insert(p.hw_enc() as u8);
        }
    }
    used.into_iter().collect()
}

/// Run `regalloc2` (plus checker in debug/test builds) for target `I`.
pub(crate) fn allocate_and_verify<I: TargetIsa>(
    graph: &PrimGraph,
) -> Result<(RaFunc, Output), CodegenError> {
    let func = RaFunc::from_graph::<I>(graph);
    let mut env = I::machine_env();
    if func.needs_rt
        && let Some(rt_hw) = I::pinned_rt_reg()
    {
        env.non_preferred_regs_by_class[0].remove(PReg::new(usize::from(rt_hw), RegClass::Int));
    }
    let out = regalloc2::run(&func, &env, &RegallocOptions::default())
        .map_err(|e| CodegenError(format!("regalloc2 failed: {e:?}")))?;
    // Ref: GHSA-grwg-pjfq-cww7 / RUSTSEC-2026-0634 — guard 24-bit regalloc2 spill-slot index wrap
    if out.num_spillslots >= (1 << 24) {
        return Err(CodegenError(
            "regalloc2 spill slots exceed 24-bit limit".into(),
        ));
    }
    #[cfg(any(debug_assertions, test))]
    {
        let mut checker = regalloc2::checker::Checker::new(&func, &env);
        checker.prepare(&out);
        checker
            .run()
            .map_err(|e| CodegenError(format!("regalloc2 checker failed: {e:?}")))?;
    }
    Ok((func, out))
}
