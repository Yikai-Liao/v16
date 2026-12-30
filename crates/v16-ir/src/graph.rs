// SPDX-License-Identifier: MIT
//! Multi-block SSA CFG graph, ergonomic builders, single-authority op typing, and formatter.

use cranelift_entity::PrimaryMap;

use crate::algebra::{BinaryOp, CmpPred, UnaryOp, cast_result_type};
use crate::op::{PrimOp, PrimVisitor};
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

/// Basic block with SSA block parameters, sequential instructions, and terminator.
#[derive(Debug, Clone)]
pub struct Block {
    pub params: Vec<(ValueId, ValType)>,
    pub insts: Vec<InstId>,
    pub term: Terminator,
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
        let entry = blocks.push(Block {
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Deopt { reason: 0 },
        });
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
        self.blocks.push(Block {
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Deopt { reason: 0 },
        })
    }

    pub fn add_block_param(&mut self, bb: BlockId, ty: ValType) -> ValueId {
        let v = self.value_types.push(ty);
        self.blocks[bb].params.push((v, ty));
        v
    }

    /// Infer and validate `op`'s result type via the single authority in `algebra.rs`.
    pub fn op_result_type(&self, op: &PrimOp) -> Result<Option<ValType>, &'static str> {
        match *op {
            PrimOp::Param { index } => self
                .param_types
                .get(usize::from(index))
                .copied()
                .map(Some)
                .ok_or("param index out of bounds"),
            PrimOp::Constant { val } => Ok(Some(val.ty())),
            PrimOp::Unary { op, val } => {
                let vt = self
                    .value_types
                    .get(val)
                    .copied()
                    .ok_or("unknown unary operand")?;
                op.result_type(vt).map(Some)
            }
            PrimOp::Binary { op, lhs, rhs } => {
                let lt = self
                    .value_types
                    .get(lhs)
                    .copied()
                    .ok_or("unknown binary lhs")?;
                let rt = self
                    .value_types
                    .get(rhs)
                    .copied()
                    .ok_or("unknown binary rhs")?;
                op.result_type(lt, rt).map(Some)
            }
            PrimOp::Compare { pred, lhs, rhs } => {
                let lt = self
                    .value_types
                    .get(lhs)
                    .copied()
                    .ok_or("unknown compare lhs")?;
                let rt = self
                    .value_types
                    .get(rhs)
                    .copied()
                    .ok_or("unknown compare rhs")?;
                pred.validate(lt, rt).map(Some)
            }
            PrimOp::Cast { to, val } => {
                let vt = self
                    .value_types
                    .get(val)
                    .copied()
                    .ok_or("unknown cast operand")?;
                cast_result_type(vt, to).map(Some)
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

    pub fn const_i64(&mut self, bb: BlockId, value: i64) -> ValueId {
        self.push(
            bb,
            PrimOp::Constant {
                val: ConstVal::I64(value),
            },
        )
    }

    pub fn const_f64(&mut self, bb: BlockId, value: f64) -> ValueId {
        self.push(
            bb,
            PrimOp::Constant {
                val: ConstVal::f64(value),
            },
        )
    }

    pub fn const_bool(&mut self, bb: BlockId, value: bool) -> ValueId {
        self.push(
            bb,
            PrimOp::Constant {
                val: ConstVal::Bool(value),
            },
        )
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
            .chain(self.blocks.values().map(|b| match b.term {
                Terminator::Jump { .. } => "Jump",
                Terminator::BranchIf { .. } => "BranchIf",
                Terminator::Return(_) => "Return",
                Terminator::ReturnPair(..) => "ReturnPair",
                Terminator::Deopt { .. } => "Deopt",
            }))
            .collect()
    }

    pub fn format_ir(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for (bid, blk) in self.blocks.iter() {
            let ps: Vec<String> = blk
                .params
                .iter()
                .map(|(v, t)| format!("v{}:{}", v.as_u32(), t.name()))
                .collect();
            lines.push(format!("bb{}({}):", bid.as_u32(), ps.join(", ")));
            for &iid in &blk.insts {
                let inst = &self.insts[iid];
                let mut fmt = IrFmt {
                    types: &self.value_types,
                    dst: inst.result.map(|(v, _)| v.as_u32()),
                    out: String::new(),
                };
                inst.op.accept(&mut fmt);
                lines.push(format!("  {}", fmt.out));
            }
            let fmt_args = |xs: &[ValueId]| {
                xs.iter()
                    .map(|v| format!("v{}", v.as_u32()))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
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

struct IrFmt<'a> {
    types: &'a PrimaryMap<ValueId, ValType>,
    dst: Option<u32>,
    out: String,
}

impl IrFmt<'_> {
    fn ty_name(&self, v: ValueId) -> &'static str {
        self.types[v].name()
    }
}

impl PrimVisitor for IrFmt<'_> {
    fn visit_param(&mut self, index: u16) {
        self.out = format!("v{} = param {index}", self.dst.unwrap_or(0));
    }

    fn visit_constant(&mut self, val: ConstVal) {
        let dst = self.dst.unwrap_or(0);
        self.out = match val {
            ConstVal::I64(v) => format!("v{dst} = const.i64 {v}"),
            ConstVal::F64(bits) => format!("v{dst} = const.f64 {}", f64::from_bits(bits)),
            ConstVal::Bool(b) => format!("v{dst} = const.bool {b}"),
        };
    }

    fn visit_unary(&mut self, op: UnaryOp, val: ValueId) {
        self.out = format!(
            "v{} = unary.{}.{} v{}",
            self.dst.unwrap_or(0),
            op.name(),
            self.ty_name(val),
            val.as_u32()
        );
    }

    fn visit_binary(&mut self, op: BinaryOp, lhs: ValueId, rhs: ValueId) {
        self.out = format!(
            "v{} = binary.{}.{} v{}, v{}",
            self.dst.unwrap_or(0),
            op.name(),
            self.ty_name(lhs),
            lhs.as_u32(),
            rhs.as_u32()
        );
    }

    fn visit_compare(&mut self, pred: CmpPred, lhs: ValueId, rhs: ValueId) {
        self.out = format!(
            "v{} = cmp.{}.{} v{}, v{}",
            self.dst.unwrap_or(0),
            pred.name(),
            self.ty_name(lhs),
            lhs.as_u32(),
            rhs.as_u32()
        );
    }

    fn visit_cast(&mut self, to: ValType, val: ValueId) {
        self.out = format!(
            "v{} = cast.{}.{} v{}",
            self.dst.unwrap_or(0),
            self.ty_name(val),
            to.name(),
            val.as_u32()
        );
    }

    fn visit_safepoint_poll(&mut self) {
        self.out = "safepoint_poll".into();
    }
}
