// SPDX-License-Identifier: MIT
//! Multi-block SSA CFG graph, ergonomic builders, single-authority op typing, and formatter.

use cranelift_entity::PrimaryMap;

use crate::algebra::{BinaryOp, CmpPred, UnaryOp, cast_result_type};
use crate::op::PrimOp;
use crate::rep::{BlockId, ConstVal, InstId, ValType, ValueId};

/// SSA instruction pairing an orthogonal operation with its optional result value.
#[derive(Debug, Clone, Copy)]
pub struct Inst {
    pub op: PrimOp,
    pub result: Option<(ValueId, ValType)>,
}

/// Block terminator transferring control or exiting native execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    Jump {
        target: BlockId,
        args: Vec<ValueId>,
    },
    BranchIf {
        cond: ValueId,
        then_bb: BlockId,
        then_args: Vec<ValueId>,
        else_bb: BlockId,
        else_args: Vec<ValueId>,
    },
    Return(ValueId),
    ReturnPair(ValueId, ValueId),
    Deopt {
        reason: u32,
    },
}

impl Terminator {
    /// Return successor `(target, edge_args)` pairs without heap allocation.
    pub fn succs(&self) -> [Option<(BlockId, &[ValueId])>; 2] {
        match self {
            Self::Jump { target, args } => [Some((*target, args)), None],
            Self::BranchIf {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => [Some((*then_bb, then_args)), Some((*else_bb, else_args))],
            Self::Return(_) | Self::ReturnPair(..) | Self::Deopt { .. } => [None, None],
        }
    }

    /// Return mutable successor `(target, edge_args)` pairs without heap allocation.
    pub fn succs_mut(&mut self) -> [Option<(&mut BlockId, &mut Vec<ValueId>)>; 2] {
        match self {
            Self::Jump { target, args } => [Some((target, args)), None],
            Self::BranchIf {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => [Some((then_bb, then_args)), Some((else_bb, else_args))],
            Self::Return(_) | Self::ReturnPair(..) | Self::Deopt { .. } => [None, None],
        }
    }

    /// Return non-edge scalar values read directly by this terminator (`cond` or return values).
    pub const fn direct_uses(&self) -> [Option<ValueId>; 2] {
        match *self {
            Self::BranchIf { cond, .. } | Self::Return(cond) => [Some(cond), None],
            Self::ReturnPair(a, b) => [Some(a), Some(b)],
            Self::Jump { .. } | Self::Deopt { .. } => [None, None],
        }
    }

    /// Canonical terminator kind name used by `PrimGraph::op_names`.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Jump { .. } => "Jump",
            Self::BranchIf { .. } => "BranchIf",
            Self::Return(_) => "Return",
            Self::ReturnPair(..) => "ReturnPair",
            Self::Deopt { .. } => "Deopt",
        }
    }
}

/// Basic block with SSA block parameters, sequential instructions, and terminator.
#[derive(Debug, Clone)]
pub struct Block {
    pub params: Vec<(ValueId, ValType)>,
    pub insts: Vec<InstId>,
    pub term: Terminator,
}

impl Block {
    fn empty() -> Self {
        Self {
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Deopt { reason: 0 },
        }
    }
}

/// Multi-block SSA CFG primitive graph.
#[derive(Debug, Clone)]
pub struct PrimGraph {
    pub param_types: Vec<ValType>,
    pub value_types: PrimaryMap<ValueId, ValType>,
    pub insts: PrimaryMap<InstId, Inst>,
    pub blocks: PrimaryMap<BlockId, Block>,
    pub entry: BlockId,
}

impl PrimGraph {
    pub fn new(param_types: Vec<ValType>) -> Self {
        let mut blocks = PrimaryMap::new();
        let entry = blocks.push(Block::empty());
        Self {
            param_types,
            value_types: PrimaryMap::new(),
            insts: PrimaryMap::new(),
            blocks,
            entry,
        }
    }

    pub fn new_i64(param_count: u16) -> Self {
        Self::new(vec![ValType::I64; usize::from(param_count)])
    }

    pub fn add_block(&mut self) -> BlockId {
        self.blocks.push(Block::empty())
    }

    pub fn add_block_param(&mut self, bb: BlockId, ty: ValType) -> ValueId {
        let v = self.value_types.push(ty);
        self.blocks[bb].params.push((v, ty));
        v
    }

    /// Infer and validate `op`'s result type via the single authority in `algebra.rs`.
    pub fn op_result_type(&self, op: &PrimOp) -> Result<Option<ValType>, &'static str> {
        let ty = |v, msg| self.value_types.get(v).copied().ok_or(msg);
        match *op {
            PrimOp::Param { index } => self
                .param_types
                .get(usize::from(index))
                .copied()
                .map(Some)
                .ok_or("param index out of bounds"),
            PrimOp::Constant { val } => Ok(Some(val.ty())),
            PrimOp::Unary { op, val } => {
                op.result_type(ty(val, "unknown unary operand")?).map(Some)
            }
            PrimOp::Binary { op, lhs, rhs } => op
                .result_type(
                    ty(lhs, "unknown binary lhs")?,
                    ty(rhs, "unknown binary rhs")?,
                )
                .map(Some),
            PrimOp::Compare { pred, lhs, rhs } => pred
                .validate(
                    ty(lhs, "unknown compare lhs")?,
                    ty(rhs, "unknown compare rhs")?,
                )
                .map(Some),
            PrimOp::Cast { to, val } => {
                cast_result_type(ty(val, "unknown cast operand")?, to).map(Some)
            }
            PrimOp::SafepointPoll {} => Ok(None),
        }
    }

    pub fn push(&mut self, bb: BlockId, op: PrimOp) -> ValueId {
        let ty = self
            .op_result_type(&op)
            .expect("valid op types")
            .expect("value-producing op");
        let v = self.value_types.push(ty);
        let id = self.insts.push(Inst {
            op,
            result: Some((v, ty)),
        });
        self.blocks[bb].insts.push(id);
        v
    }

    pub fn push_void(&mut self, bb: BlockId, op: PrimOp) -> InstId {
        debug_assert_eq!(self.op_result_type(&op), Ok(None));
        let id = self.insts.push(Inst { op, result: None });
        self.blocks[bb].insts.push(id);
        id
    }

    pub fn param(&mut self, bb: BlockId, index: u16) -> ValueId {
        self.push(bb, PrimOp::Param { index })
    }

    fn constant(&mut self, bb: BlockId, val: ConstVal) -> ValueId {
        self.push(bb, PrimOp::Constant { val })
    }

    pub fn const_i64(&mut self, bb: BlockId, value: i64) -> ValueId {
        self.constant(bb, ConstVal::I64(value))
    }

    pub fn const_f64(&mut self, bb: BlockId, value: f64) -> ValueId {
        self.constant(bb, ConstVal::f64(value))
    }

    pub fn const_bool(&mut self, bb: BlockId, value: bool) -> ValueId {
        self.constant(bb, ConstVal::Bool(value))
    }

    pub fn unary(&mut self, bb: BlockId, op: UnaryOp, val: ValueId) -> ValueId {
        self.push(bb, PrimOp::Unary { op, val })
    }

    pub fn binary(&mut self, bb: BlockId, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.push(bb, PrimOp::Binary { op, lhs, rhs })
    }

    pub fn compare(&mut self, bb: BlockId, pred: CmpPred, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.push(bb, PrimOp::Compare { pred, lhs, rhs })
    }

    pub fn cast(&mut self, bb: BlockId, to: ValType, val: ValueId) -> ValueId {
        self.push(bb, PrimOp::Cast { to, val })
    }

    pub fn safepoint(&mut self, bb: BlockId) -> InstId {
        self.push_void(bb, PrimOp::SafepointPoll {})
    }

    pub fn set_term(&mut self, bb: BlockId, term: Terminator) {
        self.blocks[bb].term = term;
    }

    pub fn op_names(&self) -> Vec<&'static str> {
        self.insts
            .values()
            .map(|i| i.op.name())
            .chain(self.blocks.values().map(|b| b.term.name()))
            .collect()
    }

    pub fn format_ir(&self) -> Vec<String> {
        let mut lines = Vec::new();
        let ty = |v: ValueId| self.value_types[v].name();
        let fmt_args = |xs: &[ValueId]| {
            xs.iter()
                .map(|v| format!("v{}", v.as_u32()))
                .collect::<Vec<_>>()
                .join(", ")
        };
        for (bid, blk) in self.blocks.iter() {
            let ps: Vec<String> = blk
                .params
                .iter()
                .map(|(v, t)| format!("v{}:{}", v.as_u32(), t.name()))
                .collect();
            lines.push(format!("bb{}({}):", bid.as_u32(), ps.join(", ")));
            for &iid in &blk.insts {
                let inst = &self.insts[iid];
                let d = inst.result.map_or(0, |(v, _)| v.as_u32());
                lines.push(match inst.op {
                    PrimOp::Param { index } => format!("  v{d} = param {index}"),
                    PrimOp::Constant { val } => match val {
                        ConstVal::I64(v) => format!("  v{d} = const.i64 {v}"),
                        ConstVal::F64(b) => format!("  v{d} = const.f64 {}", f64::from_bits(b)),
                        ConstVal::Bool(b) => format!("  v{d} = const.bool {b}"),
                    },
                    PrimOp::Unary { op, val } => {
                        format!("  v{d} = unary.{}.{} v{}", op.name(), ty(val), val.as_u32())
                    }
                    PrimOp::Binary { op, lhs, rhs } => format!(
                        "  v{d} = binary.{}.{} v{}, v{}",
                        op.name(),
                        ty(lhs),
                        lhs.as_u32(),
                        rhs.as_u32()
                    ),
                    PrimOp::Compare { pred, lhs, rhs } => format!(
                        "  v{d} = cmp.{}.{} v{}, v{}",
                        pred.name(),
                        ty(lhs),
                        lhs.as_u32(),
                        rhs.as_u32()
                    ),
                    PrimOp::Cast { to, val } => {
                        format!("  v{d} = cast.{}.{} v{}", ty(val), to.name(), val.as_u32())
                    }
                    PrimOp::SafepointPoll {} => "  safepoint_poll".into(),
                });
            }
            lines.push(match &blk.term {
                Terminator::Jump { target, args } => {
                    format!("  jump bb{}({})", target.as_u32(), fmt_args(args))
                }
                Terminator::BranchIf {
                    cond,
                    then_bb,
                    then_args,
                    else_bb,
                    else_args,
                } => format!(
                    "  br_if v{}, bb{}({}), bb{}({})",
                    cond.as_u32(),
                    then_bb.as_u32(),
                    fmt_args(then_args),
                    else_bb.as_u32(),
                    fmt_args(else_args)
                ),
                Terminator::Return(v) => format!("  return v{}", v.as_u32()),
                Terminator::ReturnPair(a, b) => {
                    format!("  return (v{}, v{})", a.as_u32(), b.as_u32())
                }
                Terminator::Deopt { reason } => format!("  deopt {reason}"),
            });
        }
        lines
    }
}
