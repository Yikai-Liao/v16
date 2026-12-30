// SPDX-License-Identifier: MIT
//! Pure Python-free Slice-0 primitive SSA DAG IR, verifier, reference oracle, and dict trait.

#![forbid(unsafe_code)]

pub use cranelift_entity::EntityRef;
use cranelift_entity::{PrimaryMap, entity_impl};
use v16_macros::define_ops;

/// SSA value identifier inside a [`PrimGraph`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ValId(u32);
entity_impl!(ValId);

/// Signed 64-bit integer comparison predicate.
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
}

define_ops! {
    Param { index: u16 }, may_run_python: false;
    ConstI64 { value: i64 }, may_run_python: false;
    AddI64Ovf { lhs: ValId, rhs: ValId }, may_run_python: false;
    SubI64Ovf { lhs: ValId, rhs: ValId }, may_run_python: false;
    MulI64Ovf { lhs: ValId, rhs: ValId }, may_run_python: false;
    CmpI64 { pred: CmpPred, lhs: ValId, rhs: ValId }, may_run_python: false;
    Return { val: ValId }, may_run_python: false;
}

/// Linearized SSA primitive graph ending in a single `Return`.
#[derive(Debug, Clone)]
pub struct PrimGraph {
    pub param_count: u16,
    pub ops: PrimaryMap<ValId, PrimOp>,
}

impl PrimGraph {
    pub fn new(param_count: u16) -> Self { Self { param_count, ops: PrimaryMap::new() } }
    pub fn push(&mut self, op: PrimOp) -> ValId { self.ops.push(op) }
    pub fn op_names(&self) -> Vec<&'static str> { self.ops.values().map(PrimOp::name).collect() }
    pub fn format_ir(&self) -> Vec<String> {
        let mut lines = Vec::with_capacity(self.ops.len());
        let mut fmt = IrFmt { cur: 0, lines: &mut lines };
        for (id, op) in self.ops.iter() {
            fmt.cur = id.as_u32();
            op.accept(&mut fmt);
        }
        lines
    }
}

struct IrFmt<'a> { cur: u32, lines: &'a mut Vec<String> }
impl IrFmt<'_> {
    fn bin(&mut self, op: &str, l: ValId, r: ValId) {
        self.lines.push(format!("v{} = {op} v{}, v{}", self.cur, l.as_u32(), r.as_u32()));
    }
}
impl PrimVisitor for IrFmt<'_> {
    fn visit_param(&mut self, idx: u16) { self.lines.push(format!("v{} = param {idx}", self.cur)); }
    fn visit_const_i64(&mut self, v: i64) { self.lines.push(format!("v{} = const_i64 {v}", self.cur)); }
    fn visit_add_i64_ovf(&mut self, l: ValId, r: ValId) { self.bin("add_i64_ovf", l, r); }
    fn visit_sub_i64_ovf(&mut self, l: ValId, r: ValId) { self.bin("sub_i64_ovf", l, r); }
    fn visit_mul_i64_ovf(&mut self, l: ValId, r: ValId) { self.bin("mul_i64_ovf", l, r); }
    fn visit_cmp_i64(&mut self, p: CmpPred, l: ValId, r: ValId) {
        self.bin(&format!("cmp_i64.{}", p.name()), l, r);
    }
    fn visit_return(&mut self, v: ValId) { self.lines.push(format!("return v{}", v.as_u32())); }
}

/// Structural invariant violation reported by [`verify_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyErr {
    Empty,
    BadParam { val: ValId, index: u16 },
    BadOperand { val: ValId, operand: ValId },
    MissingReturn,
    ReturnNotLast { val: ValId },
}

/// Verify SSA ordering, parameter bounds, non-Python effect purity, and single trailing return.
pub fn verify_graph(graph: &PrimGraph) -> Result<(), VerifyErr> {
    let len = graph.ops.len();
    if len == 0 { return Err(VerifyErr::Empty); }
    let chk = |val: ValId, operand: ValId| {
        if operand.index() >= val.index() || matches!(graph.ops[operand], PrimOp::Return { .. }) {
            return Err(VerifyErr::BadOperand { val, operand });
        }
        Ok(())
    };
    for (i, (id, op)) in graph.ops.iter().enumerate() {
        let last = i + 1 == len;
        debug_assert!(!op.may_run_python());
        match *op {
            PrimOp::Param { index } if index >= graph.param_count => return Err(VerifyErr::BadParam { val: id, index }),
            PrimOp::Param { .. } | PrimOp::ConstI64 { .. } => {}
            PrimOp::AddI64Ovf { lhs, rhs } | PrimOp::SubI64Ovf { lhs, rhs }
            | PrimOp::MulI64Ovf { lhs, rhs } | PrimOp::CmpI64 { lhs, rhs, .. } => {
                chk(id, lhs)?;
                chk(id, rhs)?;
            }
            PrimOp::Return { val } => {
                chk(id, val)?;
                if !last { return Err(VerifyErr::ReturnNotLast { val: id }); }
            }
        }
        if last && !matches!(op.kind(), PrimOpKind::Return) { return Err(VerifyErr::MissingReturn); }
    }
    Ok(())
}

/// Deopt outcome produced by [`eval_reference`] on signed 64-bit overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalDeopt { Overflow }

/// Reference interpreter oracle over a verified [`PrimGraph`].
pub fn eval_reference(graph: &PrimGraph, args: &[i64]) -> Result<i64, EvalDeopt> {
    let mut vals: Vec<i64> = Vec::with_capacity(graph.ops.len());
    for op in graph.ops.values() {
        let v = match *op {
            PrimOp::Param { index } => args[usize::from(index)],
            PrimOp::ConstI64 { value } => value,
            PrimOp::AddI64Ovf { lhs, rhs } => vals[lhs.index()].checked_add(vals[rhs.index()]).ok_or(EvalDeopt::Overflow)?,
            PrimOp::SubI64Ovf { lhs, rhs } => vals[lhs.index()].checked_sub(vals[rhs.index()]).ok_or(EvalDeopt::Overflow)?,
            PrimOp::MulI64Ovf { lhs, rhs } => vals[lhs.index()].checked_mul(vals[rhs.index()]).ok_or(EvalDeopt::Overflow)?,
            PrimOp::CmpI64 { pred, lhs, rhs } => i64::from(pred.eval_i64(vals[lhs.index()], vals[rhs.index()])),
            PrimOp::Return { val } => return Ok(vals[val.index()]),
        };
        vals.push(v);
    }
    unreachable!("verified PrimGraph always ends with Return")
}

/// Python-independent scalar/list value emitted by `#[derive(ToPyDict)]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PyFieldVal {
    Int(i64),
    UInt(u64),
    Bool(bool),
    Str(&'static str),
    String(String),
    StrList(Vec<&'static str>),
    StringList(Vec<String>),
}

macro_rules! impl_py_from {
    ($($t:ty => $v:ident),* $(,)?) => {
        $(impl From<$t> for PyFieldVal { fn from(x: $t) -> Self { Self::$v(x) } })*
    };
}
impl_py_from!(
    i64 => Int, u64 => UInt, bool => Bool, &'static str => Str,
    String => String, Vec<&'static str> => StrList, Vec<String> => StringList,
);

/// Implemented by `#[derive(ToPyDict)]` so `v16-py` converts structs generically.
pub trait ToPyDictFields {
    fn visit_py_fields(&self, emit: &mut dyn FnMut(&'static str, PyFieldVal));
}
