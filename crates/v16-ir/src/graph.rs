// SPDX-License-Identifier: MIT
//! Multi-block SSA CFG graph, ergonomic builders, single-authority op typing, and formatter.

use cranelift_entity::PrimaryMap;

use crate::algebra::{BinaryOp, CmpPred, UnaryOp, cast_result_type};
use crate::op::PrimOp;
use crate::rep::{BlockId, ConstVal, InstId, ValType, ValueId};

/// SSA instruction pairing an orthogonal operation with its optional result value.
#[derive(Debug, Clone, Copy, Hash)]
pub struct Inst {
    pub op: PrimOp,
    pub result: Option<(ValueId, ValType)>,
}

/// Block terminator transferring control or exiting native execution.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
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
    ReturnTuple(Box<[ValueId]>),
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
            Self::Return(_) | Self::ReturnTuple(_) | Self::Deopt { .. } => [None, None],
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
            Self::Return(_) | Self::ReturnTuple(_) | Self::Deopt { .. } => [None, None],
        }
    }

    /// Return non-edge scalar values read directly by this terminator (`cond` or return values).
    pub fn direct_uses(&self) -> &[ValueId] {
        match self {
            Self::BranchIf { cond, .. } | Self::Return(cond) => std::slice::from_ref(cond),
            Self::ReturnTuple(vs) => vs,
            Self::Jump { .. } | Self::Deopt { .. } => &[],
        }
    }

    /// Return all values read by this terminator, including successor edge arguments.
    pub(crate) fn uses(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.direct_uses().iter().copied().chain(
            self.succs()
                .into_iter()
                .flatten()
                .flat_map(|(_, args)| args.iter().copied()),
        )
    }

    /// Canonical terminator kind name used by `PrimGraph::op_names`.
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Jump { .. } => "Jump",
            Self::BranchIf { .. } => "BranchIf",
            Self::Return(_) => "Return",
            Self::ReturnTuple(_) => "ReturnTuple",
            Self::Deopt { .. } => "Deopt",
        }
    }
}

/// Basic block with SSA block parameters, sequential instructions, and terminator.
#[derive(Debug, Clone, Hash)]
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

#[cfg(test)]
thread_local! {
    static DIGEST_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Multi-block SSA CFG primitive graph.
#[derive(Debug, Clone)]
pub struct PrimGraph {
    pub param_types: Vec<ValType>,
    pub value_types: PrimaryMap<ValueId, ValType>,
    pub insts: PrimaryMap<InstId, Inst>,
    pub blocks: PrimaryMap<BlockId, Block>,
    pub entry: BlockId,
    domain_guards_seal: Option<u64>,
    domain_guard_insts: Vec<InstId>,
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
            domain_guards_seal: None,
            domain_guard_insts: Vec::new(),
        }
    }

    fn structural_digest(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        #[cfg(test)]
        DIGEST_CALLS.with(|c| c.set(c.get() + 1));
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.param_types.hash(&mut h);
        self.value_types.len().hash(&mut h);
        for v in self.value_types.values() {
            v.hash(&mut h);
        }
        self.insts.len().hash(&mut h);
        for i in self.insts.values() {
            i.hash(&mut h);
        }
        self.blocks.len().hash(&mut h);
        for b in self.blocks.values() {
            b.hash(&mut h);
        }
        self.entry.hash(&mut h);
        h.finish()
    }

    /// Return `true` only if `self` is unchanged since domain guards were lowered.
    pub fn domain_guards_lowered(&self) -> bool {
        if self.domain_guards_seal.is_none() && !crate::opt::has_domain_guard_op(self) {
            return true;
        }
        self.domain_guards_seal
            .is_some_and(|seal| seal == self.structural_digest())
    }

    pub(crate) fn record_domain_guard(&mut self, iid: InstId) {
        self.domain_guard_insts.push(iid);
    }

    pub(crate) fn has_domain_guards(&self) -> bool {
        !self.domain_guard_insts.is_empty()
    }

    pub(crate) fn remap_domain_guards(
        &mut self,
        map: &cranelift_entity::SecondaryMap<InstId, Option<InstId>>,
    ) {
        let old = std::mem::take(&mut self.domain_guard_insts);
        self.domain_guard_insts = old.into_iter().filter_map(|i| map[i]).collect();
    }

    pub(crate) fn take_domain_guards(&mut self) -> Vec<InstId> {
        std::mem::take(&mut self.domain_guard_insts)
    }

    pub(crate) fn seal_domain_guards(&mut self) {
        if crate::opt::has_domain_guard_op(self) {
            self.domain_guards_seal = Some(self.structural_digest());
        } else {
            self.domain_guards_seal = None;
            self.domain_guard_insts.clear();
        }
    }

    #[cfg(test)]
    pub(crate) fn take_digest_calls() -> usize {
        DIGEST_CALLS.with(|c| c.replace(0))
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
            PrimOp::Guard { cond, .. } => (ty(cond, "unknown guard cond")? == ValType::Bool)
                .then_some(None)
                .ok_or("guard cond must be bool"),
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

    pub fn guard(&mut self, bb: BlockId, cond: ValueId, reason: u32) -> InstId {
        self.push_void(
            bb,
            PrimOp::Guard {
                cond,
                invert: false,
                reason,
            },
        )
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
}
