// SPDX-License-Identifier: MIT
//! Version-agnostic CFG/SSA lifter from `island::CanonicalInstr` to verified `PrimGraph`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use pyo3::ffi;
use pyo3::{Bound, Py, PyAny, Python};
use v16_ir::{
    BinaryOp, BlockId, CmpPred, Math1, Math2, PrimGraph, Terminator, UnaryOp, ValType, ValueId,
    guards_in_loops, verify_graph,
};

use crate::island::{self, CanonBinOp, CanonCmp, CanonicalInstr, CanonicalOp, CodeMeta};

const CO_VARARGS: i32 = 0x04;
const CO_VARKEYWORDS: i32 = 0x08;
const CO_GENERATOR: i32 = 0x20;
const CO_COROUTINE: i32 = 0x80;
const CO_ASYNC_GENERATOR: i32 = 0x200;
const MAX_EXACT_F64_INT: i64 = 1i64 << 53;

/// Configurable compilation resource bounds preventing pathological compile blow-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileBudget {
    pub max_insns: usize,
    pub max_blocks: usize,
    pub max_states_per_pc: usize,
}

impl Default for CompileBudget {
    fn default() -> Self {
        Self {
            max_insns: 512,
            max_blocks: 128,
            max_states_per_pc: 4,
        }
    }
}

/// Structured lifting failure separating structural rejection from dynamic/type misses.
#[derive(Debug, Clone)]
pub enum LiftErr {
    BudgetExhausted(&'static str),
    UnsupportedGlobal {
        reason: String,
        watched_epochs: Vec<(Arc<AtomicU64>, u64)>,
    },
    UnsupportedArgTypes(String),
    Structural(String),
}

impl LiftErr {
    pub fn message(&self) -> &str {
        match self {
            Self::BudgetExhausted(m) => m,
            Self::UnsupportedGlobal { reason, .. }
            | Self::UnsupportedArgTypes(reason)
            | Self::Structural(reason) => reason,
        }
    }
}

/// Return value shape produced by a lifted native kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetKind {
    Scalar(ValType),
    Pair(ValType, ValType),
}

/// Owned strong references to stdlib objects guarded by `PyDict_AddWatcher` epochs.
#[derive(Debug, Default)]
pub struct CanonicalBuiltins {
    pub abs_fn: Option<Py<PyAny>>,
    pub math_mod: Option<Py<PyAny>>,
    pub math_dict: Option<Py<PyAny>>,
    pub math_funcs: [Option<Py<PyAny>>; 7], // sqrt, sin, cos, fabs, floor, ceil, hypot
}

impl CanonicalBuiltins {
    fn abs_ptr(&self) -> usize {
        self.abs_fn.as_ref().map_or(0, |o| o.as_ptr() as usize)
    }
    fn math_mod_ptr(&self) -> usize {
        self.math_mod.as_ref().map_or(0, |o| o.as_ptr() as usize)
    }
    fn math_dict_ptr(&self) -> *mut ffi::PyObject {
        self.math_dict
            .as_ref()
            .map_or(std::ptr::null_mut(), Py::as_ptr)
    }
}

/// Result of lifting a Python function specialized for an observed scalar signature.
pub struct LiftedFn {
    pub graph: PrimGraph,
    pub ret_kind: RetKind,
    pub param_types: Vec<ValType>,
    pub epoch_checks: Vec<(Arc<AtomicU64>, u64)>,
    pub guards_in_loop: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BuiltinKind {
    Abs,
    Int,
    Float,
    Range,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MathFn {
    Sqrt,
    Sin,
    Cos,
    Fabs,
    Floor,
    Ceil,
    Hypot,
}

impl MathFn {
    fn from_ptr(ptr: usize, b: &CanonicalBuiltins) -> Option<Self> {
        let idx = b
            .math_funcs
            .iter()
            .position(|o| o.as_ref().is_some_and(|p| p.as_ptr() as usize == ptr))?;
        Some(match idx {
            0 => Self::Sqrt,
            1 => Self::Sin,
            2 => Self::Cos,
            3 => Self::Fabs,
            4 => Self::Floor,
            5 => Self::Ceil,
            _ => Self::Hypot,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LocalShape {
    Uninit,
    Val(ValType),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StackShape {
    Val(ValType),
    NoneConst,
    Builtin(BuiltinKind),
    MathMod,
    MathFn(MathFn),
    RangeObj,                 // 3 live i64 values: start, stop, step
    RangeIter,                // 3 live i64 values: cur, stop, step
    IterTag,                  // 0 live values (extra iterator stack slot)
    Null,                     // 0 live values
    Tuple2(ValType, ValType), // 2 live values
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct FrameShape {
    locals: Vec<LocalShape>,
    stack: Vec<StackShape>,
}

#[derive(Debug, Clone)]
enum StackVals {
    None,
    One(ValueId),
    Two(ValueId, ValueId),
    Three(ValueId, ValueId, ValueId),
}

#[derive(Debug, Clone)]
struct Frame {
    locals: Vec<Option<ValueId>>,
    stack: Vec<(StackShape, StackVals)>,
}

impl Frame {
    fn shape_in(&self, g: &PrimGraph) -> FrameShape {
        FrameShape {
            locals: self
                .locals
                .iter()
                .map(|ov| ov.map_or(LocalShape::Uninit, |v| LocalShape::Val(g.value_types[v])))
                .collect(),
            stack: self.stack.iter().map(|(s, _)| *s).collect(),
        }
    }

    fn live_values(&self) -> Vec<ValueId> {
        let mut out = Vec::new();
        for v in self.locals.iter().flatten() {
            out.push(*v);
        }
        for (_, sv) in &self.stack {
            match *sv {
                StackVals::None => {}
                StackVals::One(a) => out.push(a),
                StackVals::Two(a, b) => out.extend([a, b]),
                StackVals::Three(a, b, c) => out.extend([a, b, c]),
            }
        }
        out
    }

    fn from_block_params(shape: &FrameShape, params: &[ValueId]) -> Self {
        let mut it = params.iter().copied();
        let locals = shape
            .locals
            .iter()
            .map(|ls| match ls {
                LocalShape::Uninit => None,
                LocalShape::Val(_) => Some(it.next().expect("local param")),
            })
            .collect();
        let stack = shape
            .stack
            .iter()
            .map(|&ss| {
                let sv = match ss {
                    StackShape::Val(_) => StackVals::One(it.next().expect("val param")),
                    StackShape::Tuple2(..) => {
                        StackVals::Two(it.next().expect("t0"), it.next().expect("t1"))
                    }
                    StackShape::RangeObj | StackShape::RangeIter => StackVals::Three(
                        it.next().expect("r0"),
                        it.next().expect("r1"),
                        it.next().expect("r2"),
                    ),
                    StackShape::NoneConst
                    | StackShape::Builtin(_)
                    | StackShape::MathMod
                    | StackShape::MathFn(_)
                    | StackShape::IterTag
                    | StackShape::Null => StackVals::None,
                };
                (ss, sv)
            })
            .collect();
        Self { locals, stack }
    }
}

fn shape_param_types(shape: &FrameShape) -> Vec<ValType> {
    let mut out = Vec::new();
    for ls in &shape.locals {
        if let LocalShape::Val(t) = *ls {
            out.push(t);
        }
    }
    for &ss in &shape.stack {
        match ss {
            StackShape::Val(t) => out.push(t),
            StackShape::Tuple2(a, b) => out.extend([a, b]),
            StackShape::RangeObj | StackShape::RangeIter => out.extend([ValType::I64; 3]),
            StackShape::NoneConst
            | StackShape::Builtin(_)
            | StackShape::MathMod
            | StackShape::MathFn(_)
            | StackShape::IterTag
            | StackShape::Null => {}
        }
    }
    out
}

fn map_binop(op: CanonBinOp) -> Result<BinaryOp, LiftErr> {
    match op {
        CanonBinOp::Add => Ok(BinaryOp::Add),
        CanonBinOp::Sub => Ok(BinaryOp::Sub),
        CanonBinOp::Mul => Ok(BinaryOp::Mul),
        CanonBinOp::TrueDiv => Ok(BinaryOp::Div),
        CanonBinOp::FloorDiv => Ok(BinaryOp::FloorDiv),
        CanonBinOp::Mod => Ok(BinaryOp::Mod),
        CanonBinOp::BitAnd => Ok(BinaryOp::BitAnd),
        CanonBinOp::BitOr => Ok(BinaryOp::BitOr),
        CanonBinOp::BitXor => Ok(BinaryOp::BitXor),
        CanonBinOp::LShift => Ok(BinaryOp::Shl),
        CanonBinOp::RShift => Ok(BinaryOp::Shr),
        CanonBinOp::Unsupported => Err(LiftErr::Structural("unsupported binary op".into())),
    }
}

struct LiftCtx<'a, 'py> {
    py: Python<'py>,
    meta: &'a CodeMeta<'py>,
    budget: CompileBudget,
    insns: Vec<CanonicalInstr>,
    offset_to_idx: BTreeMap<u32, usize>,
    backedge_targets: Vec<bool>,
    globals_dict: *mut ffi::PyObject,
    builtins_dict: *mut ffi::PyObject,
    canon: &'a CanonicalBuiltins,
    dict_lookup: &'a dyn Fn(
        Python<'py>,
        *mut ffi::PyObject,
        *mut ffi::PyObject,
    ) -> Option<Bound<'py, PyAny>>,
    watch_key: &'a mut dyn FnMut(
        *mut ffi::PyObject,
        *mut ffi::PyObject,
    ) -> Result<(Arc<AtomicU64>, u64), String>,
    is_bool_obj: &'a dyn Fn(*mut ffi::PyObject) -> Option<bool>,
    is_none_obj: &'a dyn Fn(*mut ffi::PyObject) -> bool,
    graph: PrimGraph,
    blocks_by_key: BTreeMap<(usize, FrameShape), BlockId>,
    states_per_pc: Vec<usize>,
    worklist: VecDeque<(usize, FrameShape, BlockId)>,
    watched_epochs: Vec<(Arc<AtomicU64>, u64)>,
    watched_ptrs: BTreeMap<usize, ()>,
    ret_kind: Option<RetKind>,
}

impl<'a, 'py> LiftCtx<'a, 'py> {
    fn val_ty(&self, v: ValueId) -> ValType {
        self.graph.value_types[v]
    }

    fn watch_dict_key(
        &mut self,
        dict: *mut ffi::PyObject,
        key: *mut ffi::PyObject,
    ) -> Result<(), LiftErr> {
        let (ep, snap) = (self.watch_key)(dict, key).map_err(LiftErr::Structural)?;
        let addr = Arc::as_ptr(&ep) as usize;
        if self.watched_ptrs.insert(addr, ()).is_none() {
            self.watched_epochs.push((ep, snap));
        }
        Ok(())
    }

    fn unsupported_global(&self, reason: &str) -> LiftErr {
        LiftErr::UnsupportedGlobal {
            reason: reason.into(),
            watched_epochs: self.watched_epochs.clone(),
        }
    }

    fn enqueue_edge(
        &mut self,
        pc: usize,
        frame: &Frame,
    ) -> Result<(BlockId, Vec<ValueId>), LiftErr> {
        if pc >= self.insns.len() {
            return Err(LiftErr::Structural("jump target out of bounds".into()));
        }
        let shape = frame.shape_in(&self.graph);
        let key = (pc, shape.clone());
        let args = frame.live_values();
        if let Some(&bb) = self.blocks_by_key.get(&key) {
            return Ok((bb, args));
        }
        if self.graph.blocks.len() >= self.budget.max_blocks {
            return Err(LiftErr::BudgetExhausted("too many CFG blocks"));
        }
        if self.states_per_pc[pc] >= self.budget.max_states_per_pc {
            return Err(LiftErr::BudgetExhausted("state specialization cap"));
        }
        self.states_per_pc[pc] += 1;
        let bb = self.graph.add_block();
        for ty in shape_param_types(&shape) {
            self.graph.add_block_param(bb, ty);
        }
        self.blocks_by_key.insert(key, bb);
        self.worklist.push_back((pc, shape, bb));
        Ok((bb, args))
    }

    fn coerce_i64(&mut self, bb: BlockId, v: ValueId) -> ValueId {
        match self.val_ty(v) {
            ValType::I64 => v,
            ValType::Bool | ValType::F64 => self.graph.cast(bb, ValType::I64, v),
        }
    }

    fn coerce_f64(&mut self, bb: BlockId, v: ValueId) -> ValueId {
        match self.val_ty(v) {
            ValType::F64 => v,
            ValType::I64 => self.graph.cast(bb, ValType::F64, v),
            ValType::Bool => {
                let i = self.graph.cast(bb, ValType::I64, v);
                self.graph.cast(bb, ValType::F64, i)
            }
        }
    }

    fn coerce_bool(&mut self, bb: BlockId, v: ValueId) -> ValueId {
        match self.val_ty(v) {
            ValType::Bool => v,
            ValType::I64 => {
                let z = self.graph.const_i64(bb, 0);
                self.graph.compare(bb, CmpPred::Ne, v, z)
            }
            ValType::F64 => {
                let z = self.graph.const_f64(bb, 0.0);
                self.graph.compare(bb, CmpPred::Ne, v, z)
            }
        }
    }

    /// Guard `|v| <= 2^53` so `Cast(I64 -> F64)` is strictly lossless vs CPython big-int/float ops.
    fn guard_exact_f64_int(&mut self, bb: &mut BlockId, v: ValueId) {
        let lo = self.graph.const_i64(*bb, -MAX_EXACT_F64_INT);
        let ok_lo = self.graph.compare(*bb, CmpPred::Ge, v, lo);
        let chk_hi = self.graph.add_block();
        let deopt_bb = self.graph.add_block();
        let cont_bb = self.graph.add_block();
        self.graph
            .set_term(deopt_bb, Terminator::Deopt { reason: 1 });
        self.graph.set_term(
            *bb,
            Terminator::BranchIf {
                cond: ok_lo,
                then_bb: chk_hi,
                then_args: vec![],
                else_bb: deopt_bb,
                else_args: vec![],
            },
        );
        let hi = self.graph.const_i64(chk_hi, MAX_EXACT_F64_INT);
        let ok_hi = self.graph.compare(chk_hi, CmpPred::Le, v, hi);
        self.graph.set_term(
            chk_hi,
            Terminator::BranchIf {
                cond: ok_hi,
                then_bb: cont_bb,
                then_args: vec![],
                else_bb: deopt_bb,
                else_args: vec![],
            },
        );
        *bb = cont_bb;
    }

    /// Guard `f.is_finite()` so `sin(inf)`/`cos(inf)` deopt to Python `ValueError`.
    fn guard_finite_f64(&mut self, bb: &mut BlockId, v: ValueId) {
        let abs_v = self.graph.unary(*bb, UnaryOp::Abs, v);
        let inf = self.graph.const_f64(*bb, f64::INFINITY);
        let ok = self.graph.compare(*bb, CmpPred::Lt, abs_v, inf);
        let deopt_bb = self.graph.add_block();
        let cont_bb = self.graph.add_block();
        self.graph
            .set_term(deopt_bb, Terminator::Deopt { reason: 1 });
        self.graph.set_term(
            *bb,
            Terminator::BranchIf {
                cond: ok,
                then_bb: cont_bb,
                then_args: vec![],
                else_bb: deopt_bb,
                else_args: vec![],
            },
        );
        *bb = cont_bb;
    }

    /// Guard `v != 0` at `range(start, stop, step)` construction rather than inside every loop step.
    fn guard_nonzero_i64(&mut self, bb: &mut BlockId, v: ValueId) {
        let z = self.graph.const_i64(*bb, 0);
        let ok = self.graph.compare(*bb, CmpPred::Ne, v, z);
        let deopt_bb = self.graph.add_block();
        let cont_bb = self.graph.add_block();
        self.graph
            .set_term(deopt_bb, Terminator::Deopt { reason: 1 });
        self.graph.set_term(
            *bb,
            Terminator::BranchIf {
                cond: ok,
                then_bb: cont_bb,
                then_args: vec![],
                else_bb: deopt_bb,
                else_args: vec![],
            },
        );
        *bb = cont_bb;
    }

    fn push_py_const(
        &mut self,
        bb: BlockId,
        obj: *mut ffi::PyObject,
        frame: &mut Frame,
    ) -> Result<(), LiftErr> {
        if let Some(i) = island::unbox_i64_exact(obj) {
            let v = self.graph.const_i64(bb, i);
            frame
                .stack
                .push((StackShape::Val(ValType::I64), StackVals::One(v)));
            Ok(())
        } else if let Some(f) = island::unbox_f64_exact(obj) {
            let v = self.graph.const_f64(bb, f);
            frame
                .stack
                .push((StackShape::Val(ValType::F64), StackVals::One(v)));
            Ok(())
        } else if let Some(b) = (self.is_bool_obj)(obj) {
            let v = self.graph.const_bool(bb, b);
            frame
                .stack
                .push((StackShape::Val(ValType::Bool), StackVals::One(v)));
            Ok(())
        } else if (self.is_none_obj)(obj) {
            frame.stack.push((StackShape::NoneConst, StackVals::None));
            Ok(())
        } else {
            Err(LiftErr::Structural("unsupported constant type".into()))
        }
    }

    fn pop_val(frame: &mut Frame) -> Result<ValueId, LiftErr> {
        match frame
            .stack
            .pop()
            .ok_or_else(|| LiftErr::Structural("stack underflow".into()))?
        {
            (StackShape::Val(_), StackVals::One(v)) => Ok(v),
            _ => Err(LiftErr::UnsupportedArgTypes(
                "expected scalar value on stack".into(),
            )),
        }
    }

    fn emit_binop(
        &mut self,
        bb: &mut BlockId,
        op: CanonBinOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LiftErr> {
        let bop = map_binop(op)?;
        let (lt, rt) = (self.val_ty(lhs), self.val_ty(rhs));
        if matches!(
            bop,
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl | BinaryOp::Shr
        ) {
            if lt == ValType::F64 || rt == ValType::F64 {
                return Err(LiftErr::UnsupportedArgTypes("bitwise op on float".into()));
            }
            if lt == ValType::Bool
                && rt == ValType::Bool
                && matches!(bop, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor)
            {
                return Err(LiftErr::UnsupportedArgTypes(
                    "bool-bool bitwise type".into(),
                ));
            }
            let (li, ri) = (self.coerce_i64(*bb, lhs), self.coerce_i64(*bb, rhs));
            return Ok(self.graph.binary(*bb, bop, li, ri));
        }
        if bop == BinaryOp::Div {
            let (lf, rf) = if lt != ValType::F64 && rt != ValType::F64 {
                let (li, ri) = (self.coerce_i64(*bb, lhs), self.coerce_i64(*bb, rhs));
                self.guard_exact_f64_int(bb, li);
                self.guard_exact_f64_int(bb, ri);
                (
                    self.graph.cast(*bb, ValType::F64, li),
                    self.graph.cast(*bb, ValType::F64, ri),
                )
            } else {
                (self.coerce_f64(*bb, lhs), self.coerce_f64(*bb, rhs))
            };
            return Ok(self.graph.binary(*bb, BinaryOp::Div, lf, rf));
        }
        let (l, r) = if lt == ValType::F64 || rt == ValType::F64 {
            (self.coerce_f64(*bb, lhs), self.coerce_f64(*bb, rhs))
        } else {
            (self.coerce_i64(*bb, lhs), self.coerce_i64(*bb, rhs))
        };
        Ok(self.graph.binary(*bb, bop, l, r))
    }

    fn emit_cmp(&mut self, bb: &mut BlockId, cmp: CanonCmp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let pred = match cmp {
            CanonCmp::Lt => CmpPred::Lt,
            CanonCmp::Le => CmpPred::Le,
            CanonCmp::Eq => CmpPred::Eq,
            CanonCmp::Ne => CmpPred::Ne,
            CanonCmp::Gt => CmpPred::Gt,
            CanonCmp::Ge => CmpPred::Ge,
        };
        let (lt, rt) = (self.val_ty(lhs), self.val_ty(rhs));
        let (l, r) = if lt == ValType::F64 || rt == ValType::F64 {
            let l = if lt != ValType::F64 {
                let li = self.coerce_i64(*bb, lhs);
                self.guard_exact_f64_int(bb, li);
                self.graph.cast(*bb, ValType::F64, li)
            } else {
                lhs
            };
            let r = if rt != ValType::F64 {
                let ri = self.coerce_i64(*bb, rhs);
                self.guard_exact_f64_int(bb, ri);
                self.graph.cast(*bb, ValType::F64, ri)
            } else {
                rhs
            };
            (l, r)
        } else {
            (self.coerce_i64(*bb, lhs), self.coerce_i64(*bb, rhs))
        };
        self.graph.compare(*bb, pred, l, r)
    }

    fn resolve_global(
        &mut self,
        bb: BlockId,
        name_idx: u32,
        push_null: bool,
    ) -> Result<(StackShape, StackVals), LiftErr> {
        let name = self
            .meta
            .name_at(name_idx)
            .ok_or_else(|| LiftErr::Structural("global name OOB".into()))?;
        self.watch_dict_key(self.globals_dict, name)?;
        let obj = match (self.dict_lookup)(self.py, self.globals_dict, name) {
            Some(o) => o,
            None => {
                self.watch_dict_key(self.builtins_dict, name)?;
                (self.dict_lookup)(self.py, self.builtins_dict, name)
                    .ok_or_else(|| self.unsupported_global("global not found"))?
            }
        };
        let raw = obj.as_ptr();
        let p = raw as usize;
        if p == self.canon.abs_ptr() && p != 0 {
            Ok((StackShape::Builtin(BuiltinKind::Abs), StackVals::None))
        } else if let Some(b) = island::classify_builtin(raw) {
            Ok((
                StackShape::Builtin(match b {
                    island::BuiltinType::Int => BuiltinKind::Int,
                    island::BuiltinType::Float => BuiltinKind::Float,
                    island::BuiltinType::Range => BuiltinKind::Range,
                }),
                StackVals::None,
            ))
        } else if p == self.canon.math_mod_ptr() && p != 0 {
            Ok((StackShape::MathMod, StackVals::None))
        } else if !push_null {
            if let Some(i) = island::unbox_i64_exact(raw) {
                let v = self.graph.const_i64(bb, i);
                Ok((StackShape::Val(ValType::I64), StackVals::One(v)))
            } else if let Some(f) = island::unbox_f64_exact(raw) {
                let v = self.graph.const_f64(bb, f);
                Ok((StackShape::Val(ValType::F64), StackVals::One(v)))
            } else if let Some(b) = (self.is_bool_obj)(raw) {
                let v = self.graph.const_bool(bb, b);
                Ok((StackShape::Val(ValType::Bool), StackVals::One(v)))
            } else {
                Err(self.unsupported_global("unsupported global object"))
            }
        } else {
            Err(self.unsupported_global("unsupported global object"))
        }
    }

    fn emit_call(&mut self, bb: &mut BlockId, argc: u32, frame: &mut Frame) -> Result<(), LiftErr> {
        let n = argc as usize;
        if frame.stack.len() < n + 1 {
            return Err(LiftErr::Structural("call stack underflow".into()));
        }
        let mut args = Vec::with_capacity(n);
        for _ in 0..n {
            args.push(Self::pop_val(frame)?);
        }
        args.reverse();
        let top = frame
            .stack
            .pop()
            .ok_or_else(|| LiftErr::Structural("call target underflow".into()))?;
        let (callee_shape, _) = if matches!(top.0, StackShape::Null) {
            frame
                .stack
                .pop()
                .ok_or_else(|| LiftErr::Structural("call target underflow after NULL".into()))?
        } else if matches!(frame.stack.last().map(|x| x.0), Some(StackShape::Null)) {
            let _ = frame.stack.pop();
            top
        } else {
            top
        };
        match callee_shape {
            StackShape::Builtin(BuiltinKind::Abs) if n == 1 => {
                let x = args[0];
                let res = match self.val_ty(x) {
                    ValType::I64 | ValType::F64 => self.graph.unary(*bb, UnaryOp::Abs, x),
                    ValType::Bool => self.graph.cast(*bb, ValType::I64, x),
                };
                frame
                    .stack
                    .push((StackShape::Val(self.val_ty(res)), StackVals::One(res)));
            }
            StackShape::Builtin(BuiltinKind::Int) if n == 1 => {
                let res = self.coerce_i64(*bb, args[0]);
                frame
                    .stack
                    .push((StackShape::Val(ValType::I64), StackVals::One(res)));
            }
            StackShape::Builtin(BuiltinKind::Float) if n == 1 => {
                let res = self.coerce_f64(*bb, args[0]);
                frame
                    .stack
                    .push((StackShape::Val(ValType::F64), StackVals::One(res)));
            }
            StackShape::Builtin(BuiltinKind::Range) if (1..=3).contains(&n) => {
                for &a in &args {
                    if !matches!(self.val_ty(a), ValType::I64 | ValType::Bool) {
                        return Err(LiftErr::UnsupportedArgTypes(
                            "range() requires int args".into(),
                        ));
                    }
                }
                let (start, stop, step) = match n {
                    1 => (
                        self.graph.const_i64(*bb, 0),
                        self.coerce_i64(*bb, args[0]),
                        self.graph.const_i64(*bb, 1),
                    ),
                    2 => (
                        self.coerce_i64(*bb, args[0]),
                        self.coerce_i64(*bb, args[1]),
                        self.graph.const_i64(*bb, 1),
                    ),
                    _ => {
                        let step = self.coerce_i64(*bb, args[2]);
                        self.guard_nonzero_i64(bb, step);
                        (
                            self.coerce_i64(*bb, args[0]),
                            self.coerce_i64(*bb, args[1]),
                            step,
                        )
                    }
                };
                frame
                    .stack
                    .push((StackShape::RangeObj, StackVals::Three(start, stop, step)));
            }
            StackShape::MathFn(MathFn::Hypot) if n == 2 => {
                let lf = self.coerce_f64(*bb, args[0]);
                let rf = self.coerce_f64(*bb, args[1]);
                let res = self.graph.binary(*bb, BinaryOp::Math(Math2::Hypot), lf, rf);
                frame
                    .stack
                    .push((StackShape::Val(ValType::F64), StackVals::One(res)));
            }
            StackShape::MathFn(mf) if n == 1 => {
                let raw = args[0];
                if matches!(mf, MathFn::Floor | MathFn::Ceil)
                    && matches!(self.val_ty(raw), ValType::I64 | ValType::Bool)
                {
                    let res = self.coerce_i64(*bb, raw);
                    frame
                        .stack
                        .push((StackShape::Val(ValType::I64), StackVals::One(res)));
                } else {
                    let x = self.coerce_f64(*bb, raw);
                    let func = match mf {
                        MathFn::Sqrt => Math1::Sqrt,
                        MathFn::Sin => {
                            self.guard_finite_f64(bb, x);
                            Math1::Sin
                        }
                        MathFn::Cos => {
                            self.guard_finite_f64(bb, x);
                            Math1::Cos
                        }
                        MathFn::Fabs => Math1::Fabs,
                        MathFn::Floor => Math1::Floor,
                        MathFn::Ceil => Math1::Ceil,
                        MathFn::Hypot => unreachable!(),
                    };
                    let fval = self.graph.unary(*bb, UnaryOp::Math(func), x);
                    let res = if matches!(mf, MathFn::Floor | MathFn::Ceil) {
                        self.graph.cast(*bb, ValType::I64, fval)
                    } else {
                        fval
                    };
                    frame
                        .stack
                        .push((StackShape::Val(self.val_ty(res)), StackVals::One(res)));
                }
            }
            StackShape::Val(_)
            | StackShape::NoneConst
            | StackShape::Builtin(_)
            | StackShape::MathMod
            | StackShape::MathFn(_)
            | StackShape::RangeObj
            | StackShape::RangeIter
            | StackShape::IterTag
            | StackShape::Null
            | StackShape::Tuple2(..) => {
                return Err(LiftErr::Structural(
                    "unsupported call target or arity".into(),
                ));
            }
        }
        Ok(())
    }

    fn record_ret(&mut self, rk: RetKind) -> Result<(), LiftErr> {
        if self.ret_kind.replace(rk).is_some_and(|prev| prev != rk) {
            return Err(LiftErr::Structural("inconsistent return shape".into()));
        }
        Ok(())
    }

    fn process_block(
        &mut self,
        start_pc: usize,
        shape: &FrameShape,
        start_bb: BlockId,
    ) -> Result<(), LiftErr> {
        let s_err = |m: &str| LiftErr::Structural(m.into());
        let params: Vec<ValueId> = self.graph.blocks[start_bb]
            .params
            .iter()
            .map(|&(v, _)| v)
            .collect();
        let mut frame = Frame::from_block_params(shape, &params);
        let mut bb = start_bb;
        if self.backedge_targets[start_pc] {
            self.graph.safepoint(bb);
        }
        let mut pc = start_pc;
        while pc < self.insns.len() {
            if pc != start_pc && self.backedge_targets[pc] {
                let (tgt, args) = self.enqueue_edge(pc, &frame)?;
                self.graph
                    .set_term(bb, Terminator::Jump { target: tgt, args });
                return Ok(());
            }
            let ins = self.insns[pc];
            let next_pc = pc + 1;
            match ins.op {
                CanonicalOp::Nop => {}
                CanonicalOp::LoadFast(idx) => {
                    let v = *frame
                        .locals
                        .get(usize::from(idx))
                        .ok_or_else(|| s_err("local OOB"))?
                        .as_ref()
                        .ok_or_else(|| s_err("uninit local"))?;
                    frame
                        .stack
                        .push((StackShape::Val(self.val_ty(v)), StackVals::One(v)));
                }
                CanonicalOp::LoadFastPair(a, b) => {
                    let va = *frame
                        .locals
                        .get(usize::from(a))
                        .ok_or_else(|| s_err("local OOB"))?
                        .as_ref()
                        .ok_or_else(|| s_err("uninit local"))?;
                    let vb = *frame
                        .locals
                        .get(usize::from(b))
                        .ok_or_else(|| s_err("local OOB"))?
                        .as_ref()
                        .ok_or_else(|| s_err("uninit local"))?;
                    frame
                        .stack
                        .push((StackShape::Val(self.val_ty(va)), StackVals::One(va)));
                    frame
                        .stack
                        .push((StackShape::Val(self.val_ty(vb)), StackVals::One(vb)));
                }
                CanonicalOp::StoreFast(idx) => {
                    let v = Self::pop_val(&mut frame)?;
                    *frame
                        .locals
                        .get_mut(usize::from(idx))
                        .ok_or_else(|| s_err("local OOB"))? = Some(v);
                }
                CanonicalOp::StoreFastPair(first, second) => {
                    let v1 = Self::pop_val(&mut frame)?;
                    let v2 = Self::pop_val(&mut frame)?;
                    *frame
                        .locals
                        .get_mut(usize::from(first))
                        .ok_or_else(|| s_err("local OOB"))? = Some(v1);
                    *frame
                        .locals
                        .get_mut(usize::from(second))
                        .ok_or_else(|| s_err("local OOB"))? = Some(v2);
                }
                CanonicalOp::StoreLoadFast(st, ld) => {
                    let v = Self::pop_val(&mut frame)?;
                    *frame
                        .locals
                        .get_mut(usize::from(st))
                        .ok_or_else(|| s_err("local OOB"))? = Some(v);
                    let lv = *frame
                        .locals
                        .get(usize::from(ld))
                        .ok_or_else(|| s_err("local OOB"))?
                        .as_ref()
                        .ok_or_else(|| s_err("uninit local"))?;
                    frame
                        .stack
                        .push((StackShape::Val(self.val_ty(lv)), StackVals::One(lv)));
                }
                CanonicalOp::LoadConst(idx) => {
                    let obj = self.meta.const_at(idx).ok_or_else(|| s_err("const OOB"))?;
                    self.push_py_const(bb, obj, &mut frame)?;
                }
                CanonicalOp::LoadSmallInt(i) => {
                    let v = self.graph.const_i64(bb, i);
                    frame
                        .stack
                        .push((StackShape::Val(ValType::I64), StackVals::One(v)));
                }
                CanonicalOp::LoadObject(obj) => {
                    if obj.is_null() {
                        return Err(s_err("null common constant"));
                    }
                    self.push_py_const(bb, obj, &mut frame)?;
                }
                CanonicalOp::LoadGlobal {
                    name_idx,
                    push_null,
                } => {
                    let gs = self.resolve_global(bb, name_idx, push_null)?;
                    frame.stack.push(gs);
                    if push_null {
                        frame.stack.push((StackShape::Null, StackVals::None));
                    }
                }
                CanonicalOp::LoadAttr {
                    name_idx,
                    load_method,
                } => {
                    let recv = frame
                        .stack
                        .pop()
                        .ok_or_else(|| s_err("LOAD_ATTR underflow"))?;
                    if recv.0 != StackShape::MathMod {
                        return Err(s_err("LOAD_ATTR non-math"));
                    }
                    let name = self
                        .meta
                        .name_at(name_idx)
                        .ok_or_else(|| s_err("attr name OOB"))?;
                    let math_dict = self.canon.math_dict_ptr();
                    self.watch_dict_key(math_dict, name)?;
                    let attr = (self.dict_lookup)(self.py, math_dict, name)
                        .ok_or_else(|| self.unsupported_global("math attr missing"))?;
                    let mf = MathFn::from_ptr(attr.as_ptr() as usize, self.canon)
                        .ok_or_else(|| self.unsupported_global("unsupported math attr"))?;
                    frame.stack.push((StackShape::MathFn(mf), StackVals::None));
                    if load_method {
                        frame.stack.push((StackShape::Null, StackVals::None));
                    }
                }
                CanonicalOp::BinaryOp(op) => {
                    let rhs = Self::pop_val(&mut frame)?;
                    let lhs = Self::pop_val(&mut frame)?;
                    let res = self.emit_binop(&mut bb, op, lhs, rhs)?;
                    frame
                        .stack
                        .push((StackShape::Val(self.val_ty(res)), StackVals::One(res)));
                }
                CanonicalOp::UnaryNeg => {
                    let v = Self::pop_val(&mut frame)?;
                    let arg = if self.val_ty(v) == ValType::Bool {
                        self.coerce_i64(bb, v)
                    } else {
                        v
                    };
                    let res = self.graph.unary(bb, UnaryOp::Neg, arg);
                    frame
                        .stack
                        .push((StackShape::Val(self.val_ty(res)), StackVals::One(res)));
                }
                CanonicalOp::UnaryInvert => {
                    let v = Self::pop_val(&mut frame)?;
                    if self.val_ty(v) == ValType::F64 {
                        return Err(LiftErr::UnsupportedArgTypes("invert float".into()));
                    }
                    let i = self.coerce_i64(bb, v);
                    let res = self.graph.unary(bb, UnaryOp::BitNot, i);
                    frame
                        .stack
                        .push((StackShape::Val(ValType::I64), StackVals::One(res)));
                }
                CanonicalOp::UnaryNot => {
                    let v = Self::pop_val(&mut frame)?;
                    let res = match self.val_ty(v) {
                        ValType::Bool | ValType::I64 => {
                            let i = self.coerce_i64(bb, v);
                            let z = self.graph.const_i64(bb, 0);
                            self.graph.compare(bb, CmpPred::Eq, i, z)
                        }
                        ValType::F64 => {
                            let z = self.graph.const_f64(bb, 0.0);
                            self.graph.compare(bb, CmpPred::Eq, v, z)
                        }
                    };
                    frame
                        .stack
                        .push((StackShape::Val(ValType::Bool), StackVals::One(res)));
                }
                CanonicalOp::CompareOp(cmp) => {
                    let rhs = Self::pop_val(&mut frame)?;
                    let lhs = Self::pop_val(&mut frame)?;
                    let res = self.emit_cmp(&mut bb, cmp, lhs, rhs);
                    frame
                        .stack
                        .push((StackShape::Val(ValType::Bool), StackVals::One(res)));
                }
                CanonicalOp::ToBool => {
                    let v = Self::pop_val(&mut frame)?;
                    let res = self.coerce_bool(bb, v);
                    frame
                        .stack
                        .push((StackShape::Val(ValType::Bool), StackVals::One(res)));
                }
                CanonicalOp::PopJumpIfFalse(off) | CanonicalOp::PopJumpIfTrue(off) => {
                    let tgt_pc = *self
                        .offset_to_idx
                        .get(&off)
                        .ok_or_else(|| s_err("bad branch target"))?;
                    let v = Self::pop_val(&mut frame)?;
                    let cond = self.coerce_bool(bb, v);
                    let (t_bb, t_args) = self.enqueue_edge(next_pc, &frame)?;
                    let (f_bb, f_args) = self.enqueue_edge(tgt_pc, &frame)?;
                    let term = if matches!(ins.op, CanonicalOp::PopJumpIfFalse(_)) {
                        Terminator::BranchIf {
                            cond,
                            then_bb: t_bb,
                            then_args: t_args,
                            else_bb: f_bb,
                            else_args: f_args,
                        }
                    } else {
                        Terminator::BranchIf {
                            cond,
                            then_bb: f_bb,
                            then_args: f_args,
                            else_bb: t_bb,
                            else_args: t_args,
                        }
                    };
                    self.graph.set_term(bb, term);
                    return Ok(());
                }
                CanonicalOp::PopJumpIfNone(off) | CanonicalOp::PopJumpIfNotNone(off) => {
                    let tgt_pc = *self
                        .offset_to_idx
                        .get(&off)
                        .ok_or_else(|| s_err("bad none branch target"))?;
                    let top = frame
                        .stack
                        .pop()
                        .ok_or_else(|| s_err("none jump underflow"))?;
                    let is_none = matches!(top.0, StackShape::NoneConst);
                    let take = if matches!(ins.op, CanonicalOp::PopJumpIfNone(_)) {
                        is_none
                    } else {
                        !is_none
                    };
                    let dst = if take { tgt_pc } else { next_pc };
                    let (j_bb, j_args) = self.enqueue_edge(dst, &frame)?;
                    self.graph.set_term(
                        bb,
                        Terminator::Jump {
                            target: j_bb,
                            args: j_args,
                        },
                    );
                    return Ok(());
                }
                CanonicalOp::Jump { target, .. } => {
                    let tgt_pc = *self
                        .offset_to_idx
                        .get(&target)
                        .ok_or_else(|| s_err("bad jump target"))?;
                    let (j_bb, j_args) = self.enqueue_edge(tgt_pc, &frame)?;
                    self.graph.set_term(
                        bb,
                        Terminator::Jump {
                            target: j_bb,
                            args: j_args,
                        },
                    );
                    return Ok(());
                }
                CanonicalOp::GetIter => {
                    let (sh, sv) = frame
                        .stack
                        .pop()
                        .ok_or_else(|| s_err("GET_ITER underflow"))?;
                    if sh != StackShape::RangeObj {
                        return Err(s_err("non-range iterator"));
                    }
                    frame.stack.push((StackShape::RangeIter, sv));
                    for _ in 1..island::abi_layout().iter_stack_slots {
                        frame.stack.push((StackShape::IterTag, StackVals::None));
                    }
                }
                CanonicalOp::ForIter { target } => {
                    let exhaust_pc = *self
                        .offset_to_idx
                        .get(&target)
                        .ok_or_else(|| s_err("bad FOR_ITER target"))?;
                    let extra = island::abi_layout().iter_stack_slots as usize - 1;
                    if frame.stack.len() < extra + 1 {
                        return Err(s_err("FOR_ITER underflow"));
                    }
                    let iter_pos = frame.stack.len() - 1 - extra;
                    let (StackShape::RangeIter, StackVals::Three(cur, stop, step)) =
                        frame.stack[iter_pos]
                    else {
                        return Err(s_err("FOR_ITER non-range"));
                    };
                    // `step != 0` was validated once when constructing the RangeObj.
                    let zero = self.graph.const_i64(bb, 0);
                    let step_pos = self.graph.compare(bb, CmpPred::Gt, step, zero);
                    let pos_bb = self.graph.add_block();
                    let neg_bb = self.graph.add_block();
                    let body_pre = self.graph.add_block();
                    self.graph.set_term(
                        bb,
                        Terminator::BranchIf {
                            cond: step_pos,
                            then_bb: pos_bb,
                            then_args: vec![],
                            else_bb: neg_bb,
                            else_args: vec![],
                        },
                    );
                    let lt = self.graph.compare(pos_bb, CmpPred::Lt, cur, stop);
                    let gt = self.graph.compare(neg_bb, CmpPred::Gt, cur, stop);

                    let mut ex_frame = frame.clone();
                    let ex_bb_tmp = self.graph.add_block();
                    let ex_dummy = self.graph.const_i64(ex_bb_tmp, 0);
                    ex_frame
                        .stack
                        .push((StackShape::Val(ValType::I64), StackVals::One(ex_dummy)));
                    let (ex_tgt, ex_args) = self.enqueue_edge(exhaust_pc, &ex_frame)?;
                    self.graph.set_term(
                        ex_bb_tmp,
                        Terminator::Jump {
                            target: ex_tgt,
                            args: ex_args,
                        },
                    );

                    let next_cur = self.graph.binary(body_pre, BinaryOp::Add, cur, step);
                    let mut body_frame = frame.clone();
                    body_frame.stack[iter_pos].1 = StackVals::Three(next_cur, stop, step);
                    body_frame
                        .stack
                        .push((StackShape::Val(ValType::I64), StackVals::One(cur)));
                    let (bd_tgt, bd_args) = self.enqueue_edge(next_pc, &body_frame)?;
                    self.graph.set_term(
                        body_pre,
                        Terminator::Jump {
                            target: bd_tgt,
                            args: bd_args,
                        },
                    );

                    self.graph.set_term(
                        pos_bb,
                        Terminator::BranchIf {
                            cond: lt,
                            then_bb: body_pre,
                            then_args: vec![],
                            else_bb: ex_bb_tmp,
                            else_args: vec![],
                        },
                    );
                    self.graph.set_term(
                        neg_bb,
                        Terminator::BranchIf {
                            cond: gt,
                            then_bb: body_pre,
                            then_args: vec![],
                            else_bb: ex_bb_tmp,
                            else_args: vec![],
                        },
                    );
                    return Ok(());
                }
                CanonicalOp::EndFor => {
                    let _ = frame
                        .stack
                        .pop()
                        .ok_or_else(|| s_err("END_FOR underflow"))?;
                }
                CanonicalOp::PopIter => {
                    let slots = island::abi_layout().iter_stack_slots as usize;
                    for _ in 0..slots {
                        let _ = frame
                            .stack
                            .pop()
                            .ok_or_else(|| s_err("POP_ITER underflow"))?;
                    }
                }
                CanonicalOp::PopTop => {
                    let _ = frame
                        .stack
                        .pop()
                        .ok_or_else(|| s_err("POP_TOP underflow"))?;
                }
                CanonicalOp::PushNull => {
                    frame.stack.push((StackShape::Null, StackVals::None));
                }
                CanonicalOp::Copy(d) => {
                    let k = d as usize;
                    if k == 0 || k > frame.stack.len() {
                        return Err(s_err("COPY OOB"));
                    }
                    let item = frame.stack[frame.stack.len() - k].clone();
                    frame.stack.push(item);
                }
                CanonicalOp::Swap(d) => {
                    let k = d as usize;
                    let len = frame.stack.len();
                    if k == 0 || k > len {
                        return Err(s_err("SWAP OOB"));
                    }
                    frame.stack.swap(len - 1, len - k);
                }
                CanonicalOp::Call(argc) => self.emit_call(&mut bb, argc, &mut frame)?,
                CanonicalOp::BuildTuple(2) => {
                    let b = Self::pop_val(&mut frame)?;
                    let a = Self::pop_val(&mut frame)?;
                    let sh = StackShape::Tuple2(self.val_ty(a), self.val_ty(b));
                    frame.stack.push((sh, StackVals::Two(a, b)));
                }
                CanonicalOp::ReturnValue => {
                    let top = frame
                        .stack
                        .pop()
                        .ok_or_else(|| s_err("RETURN_VALUE underflow"))?;
                    if !frame.stack.is_empty() {
                        return Err(s_err("non-empty stack on return"));
                    }
                    match top {
                        (StackShape::Val(t), StackVals::One(v)) => {
                            self.record_ret(RetKind::Scalar(t))?;
                            self.graph.set_term(bb, Terminator::Return(v));
                        }
                        (StackShape::Tuple2(a_t, b_t), StackVals::Two(a, b)) => {
                            self.record_ret(RetKind::Pair(a_t, b_t))?;
                            self.graph.set_term(bb, Terminator::ReturnPair(a, b));
                        }
                        _ => return Err(s_err("unsupported return shape")),
                    }
                    return Ok(());
                }
                CanonicalOp::BuildTuple(_) | CanonicalOp::Unsupported(_) => {
                    return Err(LiftErr::Structural(format!("unsupported op {:?}", ins.op)));
                }
            }
            pc = next_pc;
        }
        Err(LiftErr::Structural("fell off end of bytecode".into()))
    }
}

/// Fast structural pre-filter rejecting non-scalar code before patching `vectorcall`.
pub fn is_scalar_candidate(meta: &CodeMeta<'_>) -> bool {
    let budget = CompileBudget::default();
    if meta.kwonlyargcount != 0
        || meta.argcount > 8
        || (meta.flags
            & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR))
            != 0
        || meta.code_len == 0
    {
        return false;
    }
    let (mut count, mut prev_global) = (0usize, false);
    for item in island::decode_code(meta) {
        let Ok(ins) = item else {
            return false;
        };
        count += 1;
        if count > budget.max_insns {
            return false;
        }
        match ins.op {
            CanonicalOp::Unsupported(_) => return false,
            CanonicalOp::BuildTuple(n) if n != 2 => return false,
            CanonicalOp::LoadAttr { .. } if !prev_global => return false,
            CanonicalOp::Nop => continue,
            CanonicalOp::LoadGlobal { .. } => {
                prev_global = true;
                continue;
            }
            CanonicalOp::LoadFast(_)
            | CanonicalOp::LoadFastPair(..)
            | CanonicalOp::StoreFast(_)
            | CanonicalOp::StoreFastPair(..)
            | CanonicalOp::StoreLoadFast(..)
            | CanonicalOp::LoadConst(_)
            | CanonicalOp::LoadSmallInt(_)
            | CanonicalOp::LoadObject(_)
            | CanonicalOp::LoadAttr { .. }
            | CanonicalOp::BinaryOp(_)
            | CanonicalOp::UnaryNeg
            | CanonicalOp::UnaryInvert
            | CanonicalOp::UnaryNot
            | CanonicalOp::CompareOp(_)
            | CanonicalOp::ToBool
            | CanonicalOp::PopJumpIfFalse(_)
            | CanonicalOp::PopJumpIfTrue(_)
            | CanonicalOp::PopJumpIfNone(_)
            | CanonicalOp::PopJumpIfNotNone(_)
            | CanonicalOp::Jump { .. }
            | CanonicalOp::GetIter
            | CanonicalOp::ForIter { .. }
            | CanonicalOp::EndFor
            | CanonicalOp::PopIter
            | CanonicalOp::PopTop
            | CanonicalOp::PushNull
            | CanonicalOp::Copy(_)
            | CanonicalOp::Swap(_)
            | CanonicalOp::Call(_)
            | CanonicalOp::BuildTuple(_)
            | CanonicalOp::ReturnValue => {}
        }
        prev_global = false;
    }
    true
}

/// Lift a plain Python function specialized for `arg_types` into a verified [`PrimGraph`].
#[allow(
    clippy::too_many_arguments,
    reason = "explicit FFI hook injection keeps lifter pure"
)]
pub fn lift_function<'py>(
    py: Python<'py>,
    meta: &CodeMeta<'py>,
    globals_dict: *mut ffi::PyObject,
    builtins_dict: *mut ffi::PyObject,
    arg_types: &[ValType],
    canon: &CanonicalBuiltins,
    budget: CompileBudget,
    dict_lookup: &dyn Fn(
        Python<'py>,
        *mut ffi::PyObject,
        *mut ffi::PyObject,
    ) -> Option<Bound<'py, PyAny>>,
    watch_key: &mut dyn FnMut(
        *mut ffi::PyObject,
        *mut ffi::PyObject,
    ) -> Result<(Arc<AtomicU64>, u64), String>,
    is_bool_obj: &dyn Fn(*mut ffi::PyObject) -> Option<bool>,
    is_none_obj: &dyn Fn(*mut ffi::PyObject) -> bool,
) -> Result<LiftedFn, LiftErr> {
    if meta.kwonlyargcount != 0
        || meta.argcount != arg_types.len()
        || arg_types.len() > 8
        || (meta.flags
            & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR))
            != 0
    {
        return Err(LiftErr::Structural("unsupported signature or flags".into()));
    }
    let mut insns = Vec::new();
    let mut offset_to_idx = BTreeMap::new();
    for item in island::decode_code(meta) {
        let ins = item.map_err(|e| LiftErr::Structural(e.to_owned()))?;
        if insns.len() >= budget.max_insns {
            return Err(LiftErr::BudgetExhausted("bytecode exceeds max_insns"));
        }
        offset_to_idx.insert(ins.offset, insns.len());
        insns.push(ins);
    }
    if insns.is_empty() {
        return Err(LiftErr::Structural("empty bytecode".into()));
    }
    let mut backedge_targets = vec![false; insns.len()];
    for (i, ins) in insns.iter().enumerate() {
        let tgt_off = if let CanonicalOp::Jump {
            target,
            is_backward: true,
        } = ins.op
        {
            Some(target)
        } else if matches!(ins.op, CanonicalOp::ForIter { .. }) {
            Some(ins.offset)
        } else {
            None
        };
        if let Some(off) = tgt_off
            && let Some(&ti) = offset_to_idx.get(&off)
            && ti <= i
        {
            backedge_targets[ti] = true;
        }
    }

    let mut graph = PrimGraph::new(arg_types.to_vec());
    let entry = graph.entry;
    let start_bb = graph.add_block();
    let mut entry_args = Vec::with_capacity(arg_types.len());
    let mut entry_shape_locals = vec![LocalShape::Uninit; meta.nlocals];
    for (i, &ty) in arg_types.iter().enumerate() {
        entry_args.push(graph.param(entry, i as u16));
        graph.add_block_param(start_bb, ty);
        entry_shape_locals[i] = LocalShape::Val(ty);
    }
    graph.set_term(
        entry,
        Terminator::Jump {
            target: start_bb,
            args: entry_args,
        },
    );
    let entry_shape = FrameShape {
        locals: entry_shape_locals,
        stack: Vec::new(),
    };
    let mut states_per_pc = vec![0usize; insns.len()];
    states_per_pc[0] = 1;
    let mut blocks_by_key = BTreeMap::new();
    blocks_by_key.insert((0, entry_shape.clone()), start_bb);
    let mut worklist = VecDeque::new();
    worklist.push_back((0usize, entry_shape, start_bb));

    let mut ctx = LiftCtx {
        py,
        meta,
        budget,
        insns,
        offset_to_idx,
        backedge_targets,
        globals_dict,
        builtins_dict,
        canon,
        dict_lookup,
        watch_key,
        is_bool_obj,
        is_none_obj,
        graph,
        blocks_by_key,
        states_per_pc,
        worklist,
        watched_epochs: Vec::new(),
        watched_ptrs: BTreeMap::new(),
        ret_kind: None,
    };
    while let Some((pc, shape, bb)) = ctx.worklist.pop_front() {
        ctx.process_block(pc, &shape, bb)?;
    }
    let ret_kind = ctx
        .ret_kind
        .ok_or_else(|| LiftErr::Structural("no reachable return".into()))?;
    verify_graph(&ctx.graph).map_err(|e| LiftErr::Structural(format!("verify_graph: {e:?}")))?;
    let loop_guards = guards_in_loops(&ctx.graph);
    Ok(LiftedFn {
        graph: ctx.graph,
        ret_kind,
        param_types: arg_types.to_vec(),
        epoch_checks: ctx.watched_epochs,
        guards_in_loop: loop_guards,
    })
}
