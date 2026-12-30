// SPDX-License-Identifier: MIT
//! Pure Python-free multi-block SSA CFG IR, verifier, and Python-exact reference oracle.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

pub use cranelift_entity::EntityRef;
use cranelift_entity::{PrimaryMap, entity_impl};
use v16_macros::define_ops;

/// SSA value identifier inside a [`PrimGraph`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ValueId(u32);
entity_impl!(ValueId);

/// Instruction identifier inside a [`PrimGraph`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct InstId(u32);
entity_impl!(InstId);

/// Basic block identifier inside a [`PrimGraph`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct BlockId(u32);
entity_impl!(BlockId);

/// Primitive scalar value type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ValType { I64, F64, Bool }

/// Typed runtime value for [`eval_reference`] and ABI bit conversion.
#[derive(Debug, Clone, Copy)]
pub enum Val { I64(i64), F64(f64), Bool(bool) }

impl Val {
    pub const fn ty(self) -> ValType {
        match self { Self::I64(_) => ValType::I64, Self::F64(_) => ValType::F64, Self::Bool(_) => ValType::Bool }
    }
    pub const fn to_bits(self) -> u64 {
        match self { Self::I64(v) => v as u64, Self::F64(v) => v.to_bits(), Self::Bool(v) => v as u64 }
    }
    pub const fn from_bits(ty: ValType, bits: u64) -> Self {
        match ty {
            ValType::I64 => Self::I64(bits as i64),
            ValType::F64 => Self::F64(f64::from_bits(bits)),
            ValType::Bool => Self::Bool(bits != 0),
        }
    }
    pub fn bit_eq(self, other: Self) -> bool {
        self.ty() == other.ty() && self.to_bits() == other.to_bits()
    }
}

/// Signed integer and IEEE-754 float comparison predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpPred { Eq, Ne, Lt, Le, Gt, Ge }

impl CmpPred {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Eq => "eq", Self::Ne => "ne", Self::Lt => "lt",
            Self::Le => "le", Self::Gt => "gt", Self::Ge => "ge",
        }
    }
    pub const fn eval_i64(self, a: i64, b: i64) -> bool {
        match self {
            Self::Eq => a == b, Self::Ne => a != b, Self::Lt => a < b,
            Self::Le => a <= b, Self::Gt => a > b, Self::Ge => a >= b,
        }
    }
    pub fn eval_f64(self, a: f64, b: f64) -> bool {
        match self {
            Self::Eq => a == b, Self::Ne => a != b, Self::Lt => a < b,
            Self::Le => a <= b, Self::Gt => a > b, Self::Ge => a >= b,
        }
    }
}

/// Unary libm function identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Libm1 { Sqrt, Sin, Cos, Fabs, Floor, Ceil }
impl Libm1 {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sqrt => "sqrt", Self::Sin => "sin", Self::Cos => "cos",
            Self::Fabs => "fabs", Self::Floor => "floor", Self::Ceil => "ceil",
        }
    }
}

/// Binary libm function identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Libm2 { Hypot }
impl Libm2 {
    pub const fn name(self) -> &'static str { match self { Self::Hypot => "hypot" } }
}

/// Exact CPython `float._float_div_mod` helper (caller must deopt when `b == 0.0`).
pub fn py_divmod_f64(vx: f64, wx: f64) -> (f64, f64) {
    let mut r = vx % wx;
    let mut div = (vx - r) / wx;
    if r != 0.0 {
        if (wx < 0.0) != (r < 0.0) {
            r += wx;
            div -= 1.0;
        }
    } else if !r.is_nan() {
        r = 0.0_f64.copysign(wx);
    }
    let floordiv = if div != 0.0 {
        let mut f = div.floor();
        if div - f > 0.5 { f += 1.0; }
        f
    } else {
        0.0_f64.copysign(vx / wx)
    };
    (floordiv, r)
}

/// Exact CPython `float.__floordiv__` (caller must deopt when `b == 0.0`).
pub fn py_floordiv_f64(a: f64, b: f64) -> f64 { py_divmod_f64(a, b).0 }

/// Exact CPython `float.__mod__` (caller must deopt when `b == 0.0`).
pub fn py_mod_f64(a: f64, b: f64) -> f64 { py_divmod_f64(a, b).1 }

define_ops! {
    Param { index: u16 }, may_run_python: false;
    ConstI64 { value: i64 }, may_run_python: false;
    NegI64Ovf { val: ValueId }, may_run_python: false;
    AbsI64Ovf { val: ValueId }, may_run_python: false;
    AddI64Ovf { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    SubI64Ovf { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    MulI64Ovf { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    BitNotI64 { val: ValueId }, may_run_python: false;
    BitAndI64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    BitOrI64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    BitXorI64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    ShlI64Ovf { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    ShrI64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    FloorDivI64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    ModI64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    CmpI64 { pred: CmpPred, lhs: ValueId, rhs: ValueId }, may_run_python: false;
    ConstF64 { bits: u64 }, may_run_python: false;
    AddF64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    SubF64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    MulF64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    DivF64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    FloorDivF64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    ModF64 { lhs: ValueId, rhs: ValueId }, may_run_python: false;
    NegF64 { val: ValueId }, may_run_python: false;
    AbsF64 { val: ValueId }, may_run_python: false;
    CmpF64 { pred: CmpPred, lhs: ValueId, rhs: ValueId }, may_run_python: false;
    IntToF64 { val: ValueId }, may_run_python: false;
    F64ToInt { val: ValueId }, may_run_python: false;
    LibmUnary { func: Libm1, val: ValueId }, may_run_python: false;
    LibmBinary { func: Libm2, lhs: ValueId, rhs: ValueId }, may_run_python: false;
    SafepointPoll {}, may_run_python: false;
}

/// SSA instruction pairing an operation with its optional result value.
#[derive(Debug, Clone, Copy)]
pub struct Inst { pub op: PrimOp, pub result: Option<(ValueId, ValType)> }

/// Block terminator transferring control or exiting native execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    Jump { target: BlockId, args: Vec<ValueId> },
    BranchIf { cond: ValueId, then_bb: BlockId, then_args: Vec<ValueId>, else_bb: BlockId, else_args: Vec<ValueId> },
    Return(ValueId),
    ReturnPair(ValueId, ValueId),
    Deopt { reason: u32 },
}

/// Basic block with SSA block parameters, sequential instructions, and terminator.
#[derive(Debug, Clone)]
pub struct Block { pub params: Vec<(ValueId, ValType)>, pub insts: Vec<InstId>, pub term: Terminator }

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
        let entry = blocks.push(Block { params: Vec::new(), insts: Vec::new(), term: Terminator::Deopt { reason: 0 } });
        Self { param_types, value_types: PrimaryMap::new(), insts: PrimaryMap::new(), blocks, entry }
    }
    pub fn new_i64(param_count: u16) -> Self { Self::new(vec![ValType::I64; usize::from(param_count)]) }
    pub fn add_block(&mut self) -> BlockId {
        self.blocks.push(Block { params: Vec::new(), insts: Vec::new(), term: Terminator::Deopt { reason: 0 } })
    }
    pub fn add_block_param(&mut self, bb: BlockId, ty: ValType) -> ValueId {
        let v = self.value_types.push(ty);
        self.blocks[bb].params.push((v, ty));
        v
    }
    pub fn op_result_type(&self, op: &PrimOp) -> Option<ValType> {
        match *op {
            PrimOp::Param { index } => self.param_types.get(usize::from(index)).copied(),
            PrimOp::ConstI64 { .. } | PrimOp::NegI64Ovf { .. } | PrimOp::AbsI64Ovf { .. }
            | PrimOp::AddI64Ovf { .. } | PrimOp::SubI64Ovf { .. } | PrimOp::MulI64Ovf { .. }
            | PrimOp::BitNotI64 { .. } | PrimOp::BitAndI64 { .. } | PrimOp::BitOrI64 { .. }
            | PrimOp::BitXorI64 { .. } | PrimOp::ShlI64Ovf { .. } | PrimOp::ShrI64 { .. }
            | PrimOp::FloorDivI64 { .. } | PrimOp::ModI64 { .. } | PrimOp::F64ToInt { .. } => Some(ValType::I64),
            PrimOp::CmpI64 { .. } | PrimOp::CmpF64 { .. } => Some(ValType::Bool),
            PrimOp::ConstF64 { .. } | PrimOp::AddF64 { .. } | PrimOp::SubF64 { .. }
            | PrimOp::MulF64 { .. } | PrimOp::DivF64 { .. } | PrimOp::FloorDivF64 { .. }
            | PrimOp::ModF64 { .. } | PrimOp::NegF64 { .. } | PrimOp::AbsF64 { .. }
            | PrimOp::IntToF64 { .. } | PrimOp::LibmUnary { .. } | PrimOp::LibmBinary { .. } => Some(ValType::F64),
            PrimOp::SafepointPoll {} => None,
        }
    }
    pub fn push(&mut self, bb: BlockId, op: PrimOp) -> ValueId {
        let ty = self.op_result_type(&op).expect("value-producing op");
        let v = self.value_types.push(ty);
        let id = self.insts.push(Inst { op, result: Some((v, ty)) });
        self.blocks[bb].insts.push(id);
        v
    }
    pub fn push_void(&mut self, bb: BlockId, op: PrimOp) -> InstId {
        debug_assert!(self.op_result_type(&op).is_none());
        let id = self.insts.push(Inst { op, result: None });
        self.blocks[bb].insts.push(id);
        id
    }
    pub fn set_term(&mut self, bb: BlockId, term: Terminator) { self.blocks[bb].term = term; }
    pub fn op_names(&self) -> Vec<&'static str> {
        self.insts.values().map(|i| i.op.name()).chain(self.blocks.values().map(|b| match b.term {
            Terminator::Jump { .. } => "Jump", Terminator::BranchIf { .. } => "BranchIf",
            Terminator::Return(_) => "Return", Terminator::ReturnPair(..) => "ReturnPair", Terminator::Deopt { .. } => "Deopt",
        })).collect()
    }
    pub fn format_ir(&self) -> Vec<String> {
        let mut lines = Vec::new();
        for (bid, blk) in self.blocks.iter() {
            let ps: Vec<String> = blk.params.iter().map(|(v, t)| format!("v{}:{t:?}", v.as_u32())).collect();
            lines.push(format!("bb{}({}):", bid.as_u32(), ps.join(", ")));
            for &iid in &blk.insts {
                let inst = &self.insts[iid];
                let mut fmt = IrFmt { dst: inst.result.map(|(v, _)| v.as_u32()), out: String::new() };
                inst.op.accept(&mut fmt);
                lines.push(format!("  {}", fmt.out));
            }
            let fmt_args = |xs: &[ValueId]| xs.iter().map(|v| format!("v{}", v.as_u32())).collect::<Vec<_>>().join(", ");
            lines.push(match &blk.term {
                Terminator::Jump { target, args } => format!("  jump bb{}({})", target.as_u32(), fmt_args(args)),
                Terminator::BranchIf { cond, then_bb, then_args, else_bb, else_args } => format!(
                    "  br_if v{}, bb{}({}), bb{}({})",
                    cond.as_u32(), then_bb.as_u32(), fmt_args(then_args), else_bb.as_u32(), fmt_args(else_args)
                ),
                Terminator::Return(v) => format!("  return v{}", v.as_u32()),
                Terminator::ReturnPair(a, b) => format!("  return (v{}, v{})", a.as_u32(), b.as_u32()),
                Terminator::Deopt { reason } => format!("  deopt {reason}"),
            });
        }
        lines
    }
}

struct IrFmt { dst: Option<u32>, out: String }
impl IrFmt {
    fn u(&mut self, op: &str, v: ValueId) { self.out = format!("v{} = {op} v{}", self.dst.unwrap_or(0), v.as_u32()); }
    fn b(&mut self, op: &str, l: ValueId, r: ValueId) {
        self.out = format!("v{} = {op} v{}, v{}", self.dst.unwrap_or(0), l.as_u32(), r.as_u32());
    }
}
impl PrimVisitor for IrFmt {
    fn visit_param(&mut self, idx: u16) { self.out = format!("v{} = param {idx}", self.dst.unwrap_or(0)); }
    fn visit_const_i64(&mut self, v: i64) { self.out = format!("v{} = const_i64 {v}", self.dst.unwrap_or(0)); }
    fn visit_neg_i64_ovf(&mut self, v: ValueId) { self.u("neg_i64_ovf", v); }
    fn visit_abs_i64_ovf(&mut self, v: ValueId) { self.u("abs_i64_ovf", v); }
    fn visit_add_i64_ovf(&mut self, l: ValueId, r: ValueId) { self.b("add_i64_ovf", l, r); }
    fn visit_sub_i64_ovf(&mut self, l: ValueId, r: ValueId) { self.b("sub_i64_ovf", l, r); }
    fn visit_mul_i64_ovf(&mut self, l: ValueId, r: ValueId) { self.b("mul_i64_ovf", l, r); }
    fn visit_bit_not_i64(&mut self, v: ValueId) { self.u("bit_not_i64", v); }
    fn visit_bit_and_i64(&mut self, l: ValueId, r: ValueId) { self.b("bit_and_i64", l, r); }
    fn visit_bit_or_i64(&mut self, l: ValueId, r: ValueId) { self.b("bit_or_i64", l, r); }
    fn visit_bit_xor_i64(&mut self, l: ValueId, r: ValueId) { self.b("bit_xor_i64", l, r); }
    fn visit_shl_i64_ovf(&mut self, l: ValueId, r: ValueId) { self.b("shl_i64_ovf", l, r); }
    fn visit_shr_i64(&mut self, l: ValueId, r: ValueId) { self.b("shr_i64", l, r); }
    fn visit_floor_div_i64(&mut self, l: ValueId, r: ValueId) { self.b("floor_div_i64", l, r); }
    fn visit_mod_i64(&mut self, l: ValueId, r: ValueId) { self.b("mod_i64", l, r); }
    fn visit_cmp_i64(&mut self, p: CmpPred, l: ValueId, r: ValueId) { self.b(&format!("cmp_i64.{}", p.name()), l, r); }
    fn visit_const_f64(&mut self, bits: u64) { self.out = format!("v{} = const_f64 {}", self.dst.unwrap_or(0), f64::from_bits(bits)); }
    fn visit_add_f64(&mut self, l: ValueId, r: ValueId) { self.b("add_f64", l, r); }
    fn visit_sub_f64(&mut self, l: ValueId, r: ValueId) { self.b("sub_f64", l, r); }
    fn visit_mul_f64(&mut self, l: ValueId, r: ValueId) { self.b("mul_f64", l, r); }
    fn visit_div_f64(&mut self, l: ValueId, r: ValueId) { self.b("div_f64", l, r); }
    fn visit_floor_div_f64(&mut self, l: ValueId, r: ValueId) { self.b("floor_div_f64", l, r); }
    fn visit_mod_f64(&mut self, l: ValueId, r: ValueId) { self.b("mod_f64", l, r); }
    fn visit_neg_f64(&mut self, v: ValueId) { self.u("neg_f64", v); }
    fn visit_abs_f64(&mut self, v: ValueId) { self.u("abs_f64", v); }
    fn visit_cmp_f64(&mut self, p: CmpPred, l: ValueId, r: ValueId) { self.b(&format!("cmp_f64.{}", p.name()), l, r); }
    fn visit_int_to_f64(&mut self, v: ValueId) { self.u("int_to_f64", v); }
    fn visit_f64_to_int(&mut self, v: ValueId) { self.u("f64_to_int", v); }
    fn visit_libm_unary(&mut self, f: Libm1, v: ValueId) { self.u(&format!("libm.{}", f.name()), v); }
    fn visit_libm_binary(&mut self, f: Libm2, l: ValueId, r: ValueId) { self.b(&format!("libm.{}", f.name()), l, r); }
    fn visit_safepoint_poll(&mut self) { self.out = "safepoint_poll".into(); }
}

/// Structural invariant violation reported by [`verify_graph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyErr {
    Empty, BadEntry, EntryHasPreds, BadBlock(BlockId), BadInst(InstId), DuplicateInst(InstId),
    BadParam { inst: InstId, index: u16 }, BadValue(ValueId), DuplicateDef(ValueId),
    TypeMismatch { expected: ValType, got: ValType }, ArityMismatch { from: BlockId, to: BlockId },
    NotDominated { use_bb: BlockId, val: ValueId }, UnreachableBlock(BlockId), ReturnTypeMismatch,
}

fn op_operands(op: &PrimOp) -> Vec<(ValueId, ValType)> {
    use ValType::{F64, I64};
    match *op {
        PrimOp::Param { .. } | PrimOp::ConstI64 { .. } | PrimOp::ConstF64 { .. } | PrimOp::SafepointPoll {} => vec![],
        PrimOp::NegI64Ovf { val } | PrimOp::AbsI64Ovf { val } | PrimOp::BitNotI64 { val } | PrimOp::IntToF64 { val } => vec![(val, I64)],
        PrimOp::NegF64 { val } | PrimOp::AbsF64 { val } | PrimOp::F64ToInt { val } | PrimOp::LibmUnary { val, .. } => vec![(val, F64)],
        PrimOp::AddI64Ovf { lhs, rhs } | PrimOp::SubI64Ovf { lhs, rhs } | PrimOp::MulI64Ovf { lhs, rhs }
        | PrimOp::BitAndI64 { lhs, rhs } | PrimOp::BitOrI64 { lhs, rhs } | PrimOp::BitXorI64 { lhs, rhs }
        | PrimOp::ShlI64Ovf { lhs, rhs } | PrimOp::ShrI64 { lhs, rhs }
        | PrimOp::FloorDivI64 { lhs, rhs } | PrimOp::ModI64 { lhs, rhs } | PrimOp::CmpI64 { lhs, rhs, .. } => vec![(lhs, I64), (rhs, I64)],
        PrimOp::AddF64 { lhs, rhs } | PrimOp::SubF64 { lhs, rhs } | PrimOp::MulF64 { lhs, rhs }
        | PrimOp::DivF64 { lhs, rhs } | PrimOp::FloorDivF64 { lhs, rhs } | PrimOp::ModF64 { lhs, rhs }
        | PrimOp::CmpF64 { lhs, rhs, .. } | PrimOp::LibmBinary { lhs, rhs, .. } => vec![(lhs, F64), (rhs, F64)],
    }
}

fn term_succs(term: &Terminator) -> Vec<(BlockId, &[ValueId])> {
    match term {
        Terminator::Jump { target, args } => vec![(*target, args.as_slice())],
        Terminator::BranchIf { then_bb, then_args, else_bb, else_args, .. } => vec![(*then_bb, then_args.as_slice()), (*else_bb, else_args.as_slice())],
        Terminator::Return(_) | Terminator::ReturnPair(..) | Terminator::Deopt { .. } => vec![],
    }
}

/// Verify CFG structure, block-param arity/types, SSA uniqueness, dominance, and purity.
pub fn verify_graph(graph: &PrimGraph) -> Result<(), VerifyErr> {
    let nb = graph.blocks.len();
    if nb == 0 { return Err(VerifyErr::Empty); }
    if graph.entry.index() >= nb || !graph.blocks[graph.entry].params.is_empty() { return Err(VerifyErr::BadEntry); }
    let (mut preds, mut seen_inst, mut def_site) = (vec![Vec::new(); nb], BTreeSet::new(), BTreeMap::<ValueId, (BlockId, usize)>::new());
    let mut ret_ty: Option<(ValType, Option<ValType>)> = None;
    let chk_val = |v: ValueId, exp: ValType| -> Result<(), VerifyErr> {
        let got = graph.value_types.get(v).copied().ok_or(VerifyErr::BadValue(v))?;
        if got != exp { return Err(VerifyErr::TypeMismatch { expected: exp, got }); }
        Ok(())
    };
    let mut record_def = |v: ValueId, ty: ValType, bb: BlockId, pos: usize| -> Result<(), VerifyErr> {
        chk_val(v, ty)?;
        if def_site.insert(v, (bb, pos)).is_some() { return Err(VerifyErr::DuplicateDef(v)); }
        Ok(())
    };
    for (bb, blk) in graph.blocks.iter() {
        for &(v, ty) in &blk.params { record_def(v, ty, bb, 0)?; }
        for (idx, &iid) in blk.insts.iter().enumerate() {
            let inst = graph.insts.get(iid).ok_or(VerifyErr::BadInst(iid))?;
            if !seen_inst.insert(iid) { return Err(VerifyErr::DuplicateInst(iid)); }
            debug_assert!(!inst.op.may_run_python());
            if let PrimOp::Param { index } = inst.op && usize::from(index) >= graph.param_types.len() {
                return Err(VerifyErr::BadParam { inst: iid, index });
            }
            let expected_res = graph.op_result_type(&inst.op);
            match (expected_res, inst.result) {
                (Some(et), Some((v, gt))) if et == gt => record_def(v, gt, bb, idx + 1)?,
                (None, None) => {}
                (Some(expected), Some((_, got))) => return Err(VerifyErr::TypeMismatch { expected, got }),
                _ => return Err(VerifyErr::BadInst(iid)),
            }
        }
        for (to, args) in term_succs(&blk.term) {
            if to.index() >= nb { return Err(VerifyErr::BadBlock(to)); }
            if to == graph.entry { return Err(VerifyErr::EntryHasPreds); }
            let target_params = &graph.blocks[to].params;
            if args.len() != target_params.len() { return Err(VerifyErr::ArityMismatch { from: bb, to }); }
            for (&a, &(_, ty)) in args.iter().zip(target_params) { chk_val(a, ty)?; }
            preds[to.index()].push(bb.index());
        }
        match &blk.term {
            Terminator::BranchIf { cond, .. } => chk_val(*cond, ValType::Bool)?,
            Terminator::Return(v) => {
                let t = graph.value_types.get(*v).copied().ok_or(VerifyErr::BadValue(*v))?;
                if ret_ty.replace((t, None)).is_some_and(|prev| prev != (t, None)) { return Err(VerifyErr::ReturnTypeMismatch); }
            }
            Terminator::ReturnPair(a, b) => {
                let ta = graph.value_types.get(*a).copied().ok_or(VerifyErr::BadValue(*a))?;
                let tb = graph.value_types.get(*b).copied().ok_or(VerifyErr::BadValue(*b))?;
                if ret_ty.replace((ta, Some(tb))).is_some_and(|prev| prev != (ta, Some(tb))) { return Err(VerifyErr::ReturnTypeMismatch); }
            }
            Terminator::Jump { .. } | Terminator::Deopt { .. } => {}
        }
    }
    // Reachability DFS + reverse post-order for Cooper-Harvey-Kennedy dominators.
    let (mut visited, mut post) = (vec![false; nb], Vec::with_capacity(nb));
    fn dfs(b: usize, g: &PrimGraph, vis: &mut [bool], post: &mut Vec<usize>) {
        if vis[b] { return; }
        vis[b] = true;
        for (s, _) in term_succs(&g.blocks[BlockId::new(b)].term) { dfs(s.index(), g, vis, post); }
        post.push(b);
    }
    dfs(graph.entry.index(), graph, &mut visited, &mut post);
    for (b, &vis) in visited.iter().enumerate() { if !vis { return Err(VerifyErr::UnreachableBlock(BlockId::new(b))); } }
    post.reverse();
    let mut rpo_idx = vec![0usize; nb];
    for (i, &b) in post.iter().enumerate() { rpo_idx[b] = i; }
    let mut idom = vec![usize::MAX; nb];
    idom[graph.entry.index()] = graph.entry.index();
    let intersect = |mut a: usize, mut b: usize, idom: &[usize]| {
        while a != b {
            while rpo_idx[a] > rpo_idx[b] { a = idom[a]; }
            while rpo_idx[b] > rpo_idx[a] { b = idom[b]; }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &post[1..] {
            let mut new_idom = usize::MAX;
            for &p in &preds[b] {
                if idom[p] != usize::MAX { new_idom = if new_idom == usize::MAX { p } else { intersect(p, new_idom, &idom) }; }
            }
            if new_idom != usize::MAX && idom[b] != new_idom { idom[b] = new_idom; changed = true; }
        }
    }
    let strictly_dom = |def_b: usize, use_b: usize| {
        let mut cur = use_b;
        while cur != def_b {
            let next = idom[cur];
            if next == cur { return false; }
            cur = next;
        }
        def_b != use_b
    };
    let chk_dom = |use_bb: BlockId, use_pos: usize, val: ValueId| -> Result<(), VerifyErr> {
        let &(def_bb, def_pos) = def_site.get(&val).ok_or(VerifyErr::BadValue(val))?;
        let ok = if def_bb == use_bb { def_pos < use_pos } else { strictly_dom(def_bb.index(), use_bb.index()) };
        if ok { Ok(()) } else { Err(VerifyErr::NotDominated { use_bb, val }) }
    };
    for (bb, blk) in graph.blocks.iter() {
        for (idx, &iid) in blk.insts.iter().enumerate() {
            for (v, ty) in op_operands(&graph.insts[iid].op) { chk_val(v, ty)?; chk_dom(bb, idx + 1, v)?; }
        }
        let end = blk.insts.len() + 1;
        match &blk.term {
            Terminator::Jump { args, .. } => { for &a in args { chk_dom(bb, end, a)?; } }
            Terminator::BranchIf { cond, then_args, else_args, .. } => {
                chk_dom(bb, end, *cond)?;
                for &a in then_args.iter().chain(else_args) { chk_dom(bb, end, a)?; }
            }
            Terminator::Return(v) => chk_dom(bb, end, *v)?,
            Terminator::ReturnPair(a, b) => { chk_dom(bb, end, *a)?; chk_dom(bb, end, *b)?; }
            Terminator::Deopt { .. } => {}
        }
    }
    Ok(())
}

/// Non-value exit returned by [`eval_reference`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalExit { Deopt(u32), Safepoint, StepLimit }

/// Python-exact reference interpreter over a verified multi-block [`PrimGraph`].
pub fn eval_reference(graph: &PrimGraph, args: &[Val], step_limit: usize) -> Result<Val, EvalExit> {
    assert_eq!(args.len(), graph.param_types.len(), "arg count mismatch");
    let mut vals = vec![None::<Val>; graph.value_types.len()];
    let (mut cur, mut steps) = (graph.entry, 0usize);
    let get_i = |vals: &[Option<Val>], v: ValueId| match vals[v.index()].expect("defined") { Val::I64(x) => x, Val::F64(_) | Val::Bool(_) => unreachable!() };
    let get_f = |vals: &[Option<Val>], v: ValueId| match vals[v.index()].expect("defined") { Val::F64(x) => x, Val::I64(_) | Val::Bool(_) => unreachable!() };
    loop {
        let blk = &graph.blocks[cur];
        for &iid in &blk.insts {
            if steps >= step_limit { return Err(EvalExit::StepLimit); }
            steps += 1;
            let inst = &graph.insts[iid];
            let res = match inst.op {
                PrimOp::Param { index } => Some(args[usize::from(index)]),
                PrimOp::ConstI64 { value } => Some(Val::I64(value)),
                PrimOp::NegI64Ovf { val } => Some(Val::I64(get_i(&vals, val).checked_neg().ok_or(EvalExit::Deopt(1))?)),
                PrimOp::AbsI64Ovf { val } => Some(Val::I64(get_i(&vals, val).checked_abs().ok_or(EvalExit::Deopt(1))?)),
                PrimOp::AddI64Ovf { lhs, rhs } => Some(Val::I64(get_i(&vals, lhs).checked_add(get_i(&vals, rhs)).ok_or(EvalExit::Deopt(1))?)),
                PrimOp::SubI64Ovf { lhs, rhs } => Some(Val::I64(get_i(&vals, lhs).checked_sub(get_i(&vals, rhs)).ok_or(EvalExit::Deopt(1))?)),
                PrimOp::MulI64Ovf { lhs, rhs } => Some(Val::I64(get_i(&vals, lhs).checked_mul(get_i(&vals, rhs)).ok_or(EvalExit::Deopt(1))?)),
                PrimOp::BitNotI64 { val } => Some(Val::I64(!get_i(&vals, val))),
                PrimOp::BitAndI64 { lhs, rhs } => Some(Val::I64(get_i(&vals, lhs) & get_i(&vals, rhs))),
                PrimOp::BitOrI64 { lhs, rhs } => Some(Val::I64(get_i(&vals, lhs) | get_i(&vals, rhs))),
                PrimOp::BitXorI64 { lhs, rhs } => Some(Val::I64(get_i(&vals, lhs) ^ get_i(&vals, rhs))),
                PrimOp::ShlI64Ovf { lhs, rhs } => {
                    let (a, s) = (get_i(&vals, lhs), get_i(&vals, rhs));
                    if !(0..64).contains(&s) { return Err(EvalExit::Deopt(1)); }
                    let r = a << s;
                    if (r >> s) != a { return Err(EvalExit::Deopt(1)); }
                    Some(Val::I64(r))
                }
                PrimOp::ShrI64 { lhs, rhs } => {
                    let (a, s) = (get_i(&vals, lhs), get_i(&vals, rhs));
                    if s < 0 { return Err(EvalExit::Deopt(1)); }
                    Some(Val::I64(a >> s.min(63)))
                }
                PrimOp::FloorDivI64 { lhs, rhs } | PrimOp::ModI64 { lhs, rhs } => {
                    let (a, b) = (get_i(&vals, lhs), get_i(&vals, rhs));
                    if b == 0 || (a == i64::MIN && b == -1) { return Err(EvalExit::Deopt(1)); }
                    let (q, r) = (a / b, a % b);
                    let adj = r != 0 && (r ^ b) < 0;
                    Some(Val::I64(if matches!(inst.op, PrimOp::FloorDivI64 { .. }) { q - i64::from(adj) } else if adj { r + b } else { r }))
                }
                PrimOp::CmpI64 { pred, lhs, rhs } => Some(Val::Bool(pred.eval_i64(get_i(&vals, lhs), get_i(&vals, rhs)))),
                PrimOp::ConstF64 { bits } => Some(Val::F64(f64::from_bits(bits))),
                PrimOp::AddF64 { lhs, rhs } => Some(Val::F64(get_f(&vals, lhs) + get_f(&vals, rhs))),
                PrimOp::SubF64 { lhs, rhs } => Some(Val::F64(get_f(&vals, lhs) - get_f(&vals, rhs))),
                PrimOp::MulF64 { lhs, rhs } => Some(Val::F64(get_f(&vals, lhs) * get_f(&vals, rhs))),
                PrimOp::DivF64 { lhs, rhs } => {
                    let b = get_f(&vals, rhs);
                    if b == 0.0 { return Err(EvalExit::Deopt(1)); }
                    Some(Val::F64(get_f(&vals, lhs) / b))
                }
                PrimOp::FloorDivF64 { lhs, rhs } | PrimOp::ModF64 { lhs, rhs } => {
                    let (a, b) = (get_f(&vals, lhs), get_f(&vals, rhs));
                    if b == 0.0 { return Err(EvalExit::Deopt(1)); }
                    let (q, r) = py_divmod_f64(a, b);
                    Some(Val::F64(if matches!(inst.op, PrimOp::FloorDivF64 { .. }) { q } else { r }))
                }
                PrimOp::NegF64 { val } => Some(Val::F64(-get_f(&vals, val))),
                PrimOp::AbsF64 { val } => Some(Val::F64(get_f(&vals, val).abs())),
                PrimOp::CmpF64 { pred, lhs, rhs } => Some(Val::Bool(pred.eval_f64(get_f(&vals, lhs), get_f(&vals, rhs)))),
                PrimOp::IntToF64 { val } => Some(Val::F64(get_i(&vals, val) as f64)),
                PrimOp::F64ToInt { val } => {
                    let x = get_f(&vals, val);
                    if !(-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&x) { return Err(EvalExit::Deopt(1)); }
                    Some(Val::I64(x as i64))
                }
                PrimOp::LibmUnary { func, val } => {
                    let x = get_f(&vals, val);
                    if func == Libm1::Sqrt && x < 0.0 { return Err(EvalExit::Deopt(1)); }
                    Some(Val::F64(match func {
                        Libm1::Sqrt => x.sqrt(), Libm1::Sin => x.sin(), Libm1::Cos => x.cos(),
                        Libm1::Fabs => x.abs(), Libm1::Floor => x.floor(), Libm1::Ceil => x.ceil(),
                    }))
                }
                PrimOp::LibmBinary { func: Libm2::Hypot, lhs, rhs } => Some(Val::F64(get_f(&vals, lhs).hypot(get_f(&vals, rhs)))),
                PrimOp::SafepointPoll {} => None,
            };
            if let (Some((v, _)), Some(r)) = (inst.result, res) { vals[v.index()] = Some(r); }
        }
        if steps >= step_limit { return Err(EvalExit::StepLimit); }
        steps += 1;
        let (next, out_args): (BlockId, &[ValueId]) = match &blk.term {
            Terminator::Jump { target, args } => (*target, args),
            Terminator::BranchIf { cond, then_bb, then_args, else_bb, else_args } => {
                if matches!(vals[cond.index()], Some(Val::Bool(true))) { (*then_bb, then_args) } else { (*else_bb, else_args) }
            }
            Terminator::Return(v) => return Ok(vals[v.index()].expect("defined")),
            Terminator::ReturnPair(..) => return Err(EvalExit::Deopt(0)),
            Terminator::Deopt { reason } => return Err(EvalExit::Deopt(*reason)),
        };
        let snap: Vec<Val> = out_args.iter().map(|a| vals[a.index()].expect("defined")).collect();
        for (&(p, _), val) in graph.blocks[next].params.iter().zip(snap) { vals[p.index()] = Some(val); }
        cur = next;
    }
}
