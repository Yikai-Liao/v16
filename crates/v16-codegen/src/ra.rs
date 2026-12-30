// SPDX-License-Identifier: MIT
//! Architecture-independent `regalloc2` adapter, critical-edge splitting, and checker.

use regalloc2::{
    Block, Edit, Function, Inst, InstRange, Operand, Output, PReg, PRegSet, RegClass,
    RegallocOptions, VReg,
};
use v16_ir::{BlockId, EntityRef, PrimGraph, PrimOp, Terminator, ValType, ValueId};

use crate::isa::{CodegenError, TargetIsa};

/// Register-allocated instruction paired with the operand representation type needed by emitters.
#[derive(Clone, Copy)]
pub enum RaInst {
    Op {
        op: PrimOp,
        op_ty: ValType,
        node: u32,
    },
    Jump(usize),
    BranchIf {
        then_bb: usize,
        else_bb: usize,
    },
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
    debug_labels: Vec<(VReg, Inst, Inst, u32)>,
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

pub(crate) fn preg_sets(ints: &[u8], floats: &[u8]) -> PRegSet {
    let mut set = preg_set(RegClass::Int, ints);
    set.union_from(preg_set(RegClass::Float, floats));
    set
}

fn op_operand_type(graph: &PrimGraph, op: PrimOp, res: Option<(ValueId, ValType)>) -> ValType {
    op.uses()[0]
        .map(|u| graph.value_types[u])
        .unwrap_or_else(|| res.map_or(ValType::I64, |(_, ty)| ty))
}

impl RaFunc {
    fn from_graph<I: TargetIsa>(graph: &PrimGraph) -> Self {
        let nb = graph.blocks.len();
        let vr = |v: ValueId| VReg::new(v.index(), reg_class(graph.value_types[v]));
        let (fp0, fp1) = I::fp_call_regs();
        let call_clobbers = I::call_clobbers();

        let mut raw_preds = vec![0usize; nb];
        for blk in graph.blocks.values() {
            for (tgt, _) in blk.term.succs().into_iter().flatten() {
                raw_preds[tgt.index()] += 1;
            }
        }

        let (mut insts, mut operands, mut clobbers) = (Vec::new(), Vec::new(), Vec::new());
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
        let mut push_inst =
            |insts: &mut Vec<RaInst>, ri: RaInst, ops: Vec<Operand>, clob: PRegSet| {
                insts.push(ri);
                operands.push(ops);
                clobbers.push(clob);
            };

        for (bid, blk) in graph.blocks.iter() {
            let bi = bid.index();
            let start = insts.len();
            for &iid in &blk.insts {
                let inst = &graph.insts[iid];
                let op = inst.op;
                let op_ty = op_operand_type(graph, op, inst.result);
                let calls = I::calls_runtime(op, op_ty);
                let mut ops = Vec::with_capacity(3);
                if let Some((dst, _)) = inst.result {
                    ops.push(if calls {
                        Operand::reg_fixed_def(vr(dst), fp0)
                    } else {
                        Operand::reg_def(vr(dst))
                    });
                }
                for (idx, u) in op.uses().into_iter().flatten().enumerate() {
                    ops.push(if calls {
                        Operand::reg_fixed_use(vr(u), if idx == 0 { fp0 } else { fp1 })
                    } else {
                        Operand::reg_use(vr(u))
                    });
                }
                push_inst(
                    &mut insts,
                    RaInst::Op {
                        op,
                        op_ty,
                        node: iid.as_u32(),
                    },
                    ops,
                    if calls {
                        call_clobbers
                    } else {
                        PRegSet::empty()
                    },
                );
            }
            let (term_inst, term_ops) = match &blk.term {
                Terminator::Jump { target, args } => {
                    blocks[bi].succs.push(Block::new(target.index()));
                    blocks[bi]
                        .edge_args
                        .push(args.iter().copied().map(vr).collect());
                    (RaInst::Jump(target.index()), Vec::new())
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
                    (
                        RaInst::BranchIf {
                            then_bb: t_id,
                            else_bb: e_id,
                        },
                        vec![Operand::reg_use(vr(*cond))],
                    )
                }
                Terminator::Return(v) => (RaInst::Return, vec![Operand::reg_use(vr(*v))]),
                Terminator::ReturnPair(a, b) => (
                    RaInst::ReturnPair,
                    vec![Operand::reg_use(vr(*a)), Operand::reg_use(vr(*b))],
                ),
                Terminator::Deopt { .. } => (RaInst::Deopt, Vec::new()),
            };
            push_inst(&mut insts, term_inst, term_ops, PRegSet::empty());
            blocks[bi].range = InstRange::new(Inst::new(start), Inst::new(insts.len()));
        }

        for (target, args) in trampolines {
            let start = insts.len();
            push_inst(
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
        for b in 0..blocks.len() {
            let succs = blocks[b].succs.clone();
            for s in succs {
                blocks[s.index()].preds.push(Block::new(b));
            }
        }
        let end_inst = Inst::new(insts.len());
        let debug_labels = (0..graph.value_types.len())
            .map(|i| {
                (
                    VReg::new(i, reg_class(graph.value_types[ValueId::new(i)])),
                    Inst::new(0),
                    end_inst,
                    i as u32,
                )
            })
            .collect();
        Self {
            insts,
            operands,
            clobbers,
            blocks,
            debug_labels,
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
    fn debug_value_labels(&self) -> &[(VReg, Inst, Inst, u32)] {
        &self.debug_labels
    }
    fn spillslot_size(&self, _: RegClass) -> usize {
        1
    }
}

/// Count distinct virtual registers assigned any stack [`regalloc2::SpillSlot`] across their live ranges.
pub(crate) fn count_spilled_vregs(out: &Output) -> u32 {
    let mut count = 0u32;
    let mut last: Option<u32> = None;
    for &(label, _, _, alloc) in &out.debug_locations {
        if alloc.is_stack() && last != Some(label) {
            last = Some(label);
            count += 1;
        }
    }
    count
}

pub(crate) fn used_callee_saves(out: &Output, ids: &[u8]) -> Vec<u8> {
    let mut used = Vec::new();
    let edit_allocs = out
        .edits
        .iter()
        .flat_map(|(_, Edit::Move { from, to })| [*from, *to]);
    for a in out.allocs.iter().copied().chain(edit_allocs) {
        if let Some(p) = a.as_reg()
            && p.class() == RegClass::Int
        {
            let hw = p.hw_enc() as u8;
            if ids.contains(&hw) && !used.contains(&hw) {
                used.push(hw);
            }
        }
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
