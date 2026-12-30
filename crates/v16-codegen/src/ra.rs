// SPDX-License-Identifier: MIT
//! Architecture-independent `regalloc2` adapter, critical-edge splitting, and checker.

use regalloc2::{
    Allocation, Block, Edit, Function, Inst, InstRange, Operand, Output, PReg, PRegSet, RegClass,
    RegallocOptions, VReg,
};
use v16_ir::{BlockId, EntityRef, PrimGraph, PrimOp, Terminator, UnaryOp, ValType, ValueId};

use crate::isa::{CodegenError, TargetIsa};

/// Register-allocated instruction paired with the operand representation type needed by emitters.
pub enum RaInst {
    Op { op: PrimOp, op_ty: ValType },
    Jump(usize),
    BranchIf { then_bb: usize, else_bb: usize },
    Return,
    ReturnPair,
    Deopt,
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
    operands: Vec<Vec<Operand>>,
    clobbers: Vec<PRegSet>,
    blocks: Vec<RaBlock>,
    entry: Block,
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

fn op_operand_type(graph: &PrimGraph, op: PrimOp, res: Option<(ValueId, ValType)>) -> ValType {
    match op {
        PrimOp::Param { .. } => res.expect("param result").1,
        PrimOp::Constant { val } => val.ty(),
        PrimOp::Unary { val, .. } | PrimOp::Cast { val, .. } => graph.value_types[val],
        PrimOp::Binary { lhs, .. } | PrimOp::Compare { lhs, .. } => graph.value_types[lhs],
        PrimOp::SafepointPoll {} => ValType::I64,
    }
}

impl RaFunc {
    fn from_graph<I: TargetIsa>(graph: &PrimGraph) -> Self {
        let nb = graph.blocks.len();
        let vr = |v: ValueId| VReg::new(v.index(), reg_class(graph.value_types[v]));
        let (fp0, fp1) = I::fp_call_regs();
        let call_clobbers = I::call_clobbers();

        let mut raw_preds = vec![0usize; nb];
        for blk in graph.blocks.values() {
            match &blk.term {
                Terminator::Jump { target, .. } => raw_preds[target.index()] += 1,
                Terminator::BranchIf {
                    then_bb, else_bb, ..
                } => {
                    raw_preds[then_bb.index()] += 1;
                    raw_preds[else_bb.index()] += 1;
                }
                Terminator::Return(_) | Terminator::ReturnPair(..) | Terminator::Deopt { .. } => {}
            }
        }

        let mut insts = Vec::new();
        let mut operands = Vec::new();
        let mut clobbers = Vec::new();
        let mut blocks: Vec<RaBlock> = (0..nb)
            .map(|i| RaBlock {
                range: InstRange::new(Inst::new(0), Inst::new(0)),
                succs: Vec::new(),
                preds: Vec::new(),
                params: graph.blocks[BlockId::new(i)]
                    .params
                    .iter()
                    .map(|&(v, _)| vr(v))
                    .collect(),
                edge_args: Vec::new(),
            })
            .collect();
        let mut trampolines: Vec<(usize, Vec<VReg>)> = Vec::new();

        for (bid, blk) in graph.blocks.iter() {
            let bi = bid.index();
            let start = insts.len();
            for &iid in &blk.insts {
                let inst = &graph.insts[iid];
                let op = inst.op;
                let res = inst.result;
                let op_ty = op_operand_type(graph, op, res);
                let mut ops = Vec::new();
                let mut clob = PRegSet::empty();
                match op {
                    PrimOp::Param { .. } | PrimOp::Constant { .. } | PrimOp::SafepointPoll {} => {
                        if let Some((dst, _)) = res {
                            ops.push(Operand::reg_def(vr(dst)));
                        }
                    }
                    PrimOp::Unary {
                        op: UnaryOp::Math(_),
                        val,
                    } => {
                        let (dst, _) = res.expect("math unary result");
                        ops.push(Operand::reg_fixed_def(vr(dst), fp0));
                        ops.push(Operand::reg_fixed_use(vr(val), fp0));
                        clob = call_clobbers;
                    }
                    PrimOp::Unary {
                        op: UnaryOp::Neg | UnaryOp::Abs | UnaryOp::BitNot,
                        val,
                    }
                    | PrimOp::Cast { val, .. } => {
                        let (dst, _) = res.expect("unary/cast result");
                        ops.push(Operand::reg_def(vr(dst)));
                        ops.push(Operand::reg_use(vr(val)));
                    }
                    PrimOp::Binary { lhs, rhs, .. } => {
                        let (dst, _) = res.expect("binary result");
                        if I::calls_runtime(op, op_ty) {
                            ops.push(Operand::reg_fixed_def(vr(dst), fp0));
                            ops.push(Operand::reg_fixed_use(vr(lhs), fp0));
                            ops.push(Operand::reg_fixed_use(vr(rhs), fp1));
                            clob = call_clobbers;
                        } else {
                            ops.push(Operand::reg_def(vr(dst)));
                            ops.push(Operand::reg_use(vr(lhs)));
                            ops.push(Operand::reg_use(vr(rhs)));
                        }
                    }
                    PrimOp::Compare { lhs, rhs, .. } => {
                        let (dst, _) = res.expect("compare result");
                        ops.push(Operand::reg_def(vr(dst)));
                        ops.push(Operand::reg_use(vr(lhs)));
                        ops.push(Operand::reg_use(vr(rhs)));
                    }
                }
                insts.push(RaInst::Op { op, op_ty });
                operands.push(ops);
                clobbers.push(clob);
            }
            match &blk.term {
                Terminator::Jump { target, args } => {
                    blocks[bi].succs.push(Block::new(target.index()));
                    blocks[bi]
                        .edge_args
                        .push(args.iter().copied().map(vr).collect());
                    insts.push(RaInst::Jump(target.index()));
                    operands.push(Vec::new());
                    clobbers.push(PRegSet::empty());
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
                        let vargs: Vec<VReg> = args.iter().copied().map(vr).collect();
                        if raw_preds[tgt.index()] > 1 || dup {
                            let tid = nb + trampolines.len();
                            trampolines.push((tgt.index(), vargs));
                            (tid, Vec::new())
                        } else {
                            (tgt.index(), vargs)
                        }
                    };
                    let (t_id, t_args) = map_edge(*then_bb, then_args);
                    let (e_id, e_args) = map_edge(*else_bb, else_args);
                    blocks[bi]
                        .succs
                        .extend([Block::new(t_id), Block::new(e_id)]);
                    blocks[bi].edge_args.extend([t_args, e_args]);
                    insts.push(RaInst::BranchIf {
                        then_bb: t_id,
                        else_bb: e_id,
                    });
                    operands.push(vec![Operand::reg_use(vr(*cond))]);
                    clobbers.push(PRegSet::empty());
                }
                Terminator::Return(v) => {
                    insts.push(RaInst::Return);
                    operands.push(vec![Operand::reg_use(vr(*v))]);
                    clobbers.push(PRegSet::empty());
                }
                Terminator::ReturnPair(a, b) => {
                    insts.push(RaInst::ReturnPair);
                    operands.push(vec![Operand::reg_use(vr(*a)), Operand::reg_use(vr(*b))]);
                    clobbers.push(PRegSet::empty());
                }
                Terminator::Deopt { .. } => {
                    insts.push(RaInst::Deopt);
                    operands.push(Vec::new());
                    clobbers.push(PRegSet::empty());
                }
            }
            blocks[bi].range = InstRange::new(Inst::new(start), Inst::new(insts.len()));
        }

        for (target, args) in trampolines {
            let start = insts.len();
            insts.push(RaInst::Jump(target));
            operands.push(Vec::new());
            clobbers.push(PRegSet::empty());
            blocks.push(RaBlock {
                range: InstRange::new(Inst::new(start), Inst::new(insts.len())),
                succs: vec![Block::new(target)],
                preds: Vec::new(),
                params: Vec::new(),
                edge_args: vec![args],
            });
        }
        for b in 0..blocks.len() {
            let succs = blocks[b].succs.clone();
            for s in succs {
                blocks[s.index()].preds.push(Block::new(b));
            }
        }
        Self {
            insts,
            operands,
            clobbers,
            blocks,
            entry: Block::new(graph.entry.index()),
            num_vregs: graph.value_types.len(),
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
        self.entry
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
        matches!(
            self.insts[i.index()],
            RaInst::Return | RaInst::ReturnPair | RaInst::Deopt
        )
    }
    fn is_branch(&self, i: Inst) -> bool {
        matches!(
            self.insts[i.index()],
            RaInst::Jump(_) | RaInst::BranchIf { .. }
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

pub(crate) fn used_callee_saves(out: &Output, ids: &[u8]) -> Vec<u8> {
    let mut used = Vec::new();
    let mut mark = |a: Allocation| {
        if let Some(p) = a.as_reg()
            && p.class() == RegClass::Int
        {
            let hw = p.hw_enc() as u8;
            if ids.contains(&hw) && !used.contains(&hw) {
                used.push(hw);
            }
        }
    };
    for &a in &out.allocs {
        mark(a);
    }
    for (_, Edit::Move { from, to }) in &out.edits {
        mark(*from);
        mark(*to);
    }
    used.sort_unstable();
    used
}

/// Run `regalloc2` (plus checker in debug/test builds) for target `I`.
pub(crate) fn allocate_and_verify<I: TargetIsa>(
    graph: &PrimGraph,
) -> Result<(RaFunc, Output), CodegenError> {
    let func = RaFunc::from_graph::<I>(graph);
    let env = I::machine_env();
    let out = regalloc2::run(&func, &env, &RegallocOptions::default())
        .map_err(|e| CodegenError(format!("regalloc2 failed: {e:?}")))?;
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
