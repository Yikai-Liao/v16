// SPDX-License-Identifier: MIT
//! Version-agnostic CFG/SSA lifter from `island::CanonicalInstr` to verified `PrimGraph`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use pyo3::ffi;
use pyo3::Python;
use v16_ir::{
    BlockId, CmpPred, Libm1, Libm2, PrimGraph, PrimOp, Terminator, ValType, ValueId, verify_graph,
};

use crate::island::{
    self, CanonBinOp, CanonCmp, CanonicalInstr, CanonicalOp, CodeMeta,
};

const CO_VARARGS: i32 = 0x04;
const CO_VARKEYWORDS: i32 = 0x08;
const CO_GENERATOR: i32 = 0x20;
const CO_COROUTINE: i32 = 0x80;
const CO_ASYNC_GENERATOR: i32 = 0x200;
const MAX_INSNS: usize = 512;
const MAX_BLOCKS: usize = 128;
const MAX_STATES_PER_PC: usize = 4;
const MAX_EXACT_F64_INT: i64 = 1i64 << 53;

/// Return value shape produced by a lifted native kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetKind {
    Scalar(ValType),
    Pair(ValType, ValType),
}

/// Canonical pointers to stdlib objects guarded by `PyDict_AddWatcher` epochs.
#[derive(Debug, Clone, Copy, Default)]
pub struct CanonicalBuiltins {
    pub abs_fn: usize,
    pub math_mod: usize,
    pub math_dict: usize,
    pub math_funcs: [usize; 7], // sqrt, sin, cos, fabs, floor, ceil, hypot
}

/// Result of lifting a Python function specialized for an observed scalar signature.
pub struct LiftedFn {
    pub graph: PrimGraph,
    pub ret_kind: RetKind,
    pub param_types: Vec<ValType>,
    pub watch_globals: bool,
    pub watch_builtins: bool,
    pub watch_math: bool,
    pub guards_in_loop: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BuiltinKind { Abs, Int, Float, Range }

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MathFn { Sqrt, Sin, Cos, Fabs, Floor, Ceil, Hypot }

impl MathFn {
    fn from_ptr(ptr: usize, b: &CanonicalBuiltins) -> Option<Self> {
        let idx = b.math_funcs.iter().position(|&p| p != 0 && p == ptr)?;
        Some(match idx {
            0 => Self::Sqrt, 1 => Self::Sin, 2 => Self::Cos,
            3 => Self::Fabs, 4 => Self::Floor, 5 => Self::Ceil, _ => Self::Hypot,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum LocalShape { Uninit, Val(ValType) }

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StackShape {
    Val(ValType),
    NoneConst,
    Builtin(BuiltinKind),
    MathMod,
    MathFn(MathFn),
    RangeObj,     // 3 live i64 values: start, stop, step
    RangeIter,    // 3 live i64 values: cur, stop, step
    IterTag,      // 0 live values (3.15 extra iterator stack slot)
    Null,         // 0 live values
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
        for v in self.locals.iter().flatten() { out.push(*v); }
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
        let locals = shape.locals.iter().map(|ls| match ls {
            LocalShape::Uninit => None,
            LocalShape::Val(_) => Some(it.next().expect("local param")),
        }).collect();
        let stack = shape.stack.iter().map(|&ss| {
            let sv = match ss {
                StackShape::Val(_) => StackVals::One(it.next().expect("val param")),
                StackShape::Tuple2(..) => StackVals::Two(it.next().expect("t0"), it.next().expect("t1")),
                StackShape::RangeObj | StackShape::RangeIter => StackVals::Three(
                    it.next().expect("r0"), it.next().expect("r1"), it.next().expect("r2"),
                ),
                StackShape::NoneConst | StackShape::Builtin(_) | StackShape::MathMod
                | StackShape::MathFn(_) | StackShape::IterTag | StackShape::Null => StackVals::None,
            };
            (ss, sv)
        }).collect();
        Self { locals, stack }
    }
}

fn shape_param_types(shape: &FrameShape) -> Vec<ValType> {
    let mut out = Vec::new();
    for ls in &shape.locals {
        if let LocalShape::Val(t) = *ls { out.push(t); }
    }
    for &ss in &shape.stack {
        match ss {
            StackShape::Val(t) => out.push(t),
            StackShape::Tuple2(a, b) => out.extend([a, b]),
            StackShape::RangeObj | StackShape::RangeIter => out.extend([ValType::I64; 3]),
            StackShape::NoneConst | StackShape::Builtin(_) | StackShape::MathMod
            | StackShape::MathFn(_) | StackShape::IterTag | StackShape::Null => {}
        }
    }
    out
}

struct LiftCtx<'a, 'py> {
    meta: &'a CodeMeta<'py>,
    insns: Vec<CanonicalInstr>,
    offset_to_idx: BTreeMap<u32, usize>,
    backedge_targets: Vec<bool>,
    globals_dict: *mut ffi::PyObject,
    builtins_dict: *mut ffi::PyObject,
    canon: &'a CanonicalBuiltins,
    dict_lookup: &'a dyn Fn(*mut ffi::PyObject, *mut ffi::PyObject) -> Option<*mut ffi::PyObject>,
    is_bool_obj: &'a dyn Fn(*mut ffi::PyObject) -> Option<bool>,
    is_none_obj: &'a dyn Fn(*mut ffi::PyObject) -> bool,
    graph: PrimGraph,
    blocks_by_key: BTreeMap<(usize, FrameShape), BlockId>,
    states_per_pc: Vec<usize>,
    worklist: VecDeque<(usize, FrameShape, BlockId)>,
    watch_globals: bool,
    watch_builtins: bool,
    watch_math: bool,
    ret_kind: Option<RetKind>,
}

impl<'a, 'py> LiftCtx<'a, 'py> {
    fn val_ty(&self, v: ValueId) -> ValType { self.graph.value_types[v] }

    fn enqueue_edge(&mut self, from_bb: BlockId, pc: usize, frame: &Frame) -> Result<(BlockId, Vec<ValueId>), String> {
        if pc >= self.insns.len() { return Err("jump target out of bounds".into()); }
        let shape = frame.shape_in(&self.graph);
        let key = (pc, shape.clone());
        let args = frame.live_values();
        if let Some(&bb) = self.blocks_by_key.get(&key) {
            return Ok((bb, args));
        }
        if self.graph.blocks.len() >= MAX_BLOCKS { return Err("too many CFG blocks".into()); }
        if self.states_per_pc[pc] >= MAX_STATES_PER_PC { return Err("state specialization cap".into()); }
        self.states_per_pc[pc] += 1;
        let bb = self.graph.add_block();
        for ty in shape_param_types(&shape) {
            self.graph.add_block_param(bb, ty);
        }
        let _ = from_bb;
        self.blocks_by_key.insert(key, bb);
        self.worklist.push_back((pc, shape, bb));
        Ok((bb, args))
    }

    fn bool_to_i64(&mut self, bb: &mut BlockId, b: ValueId) -> ValueId {
        let one_bb = self.graph.add_block();
        let zero_bb = self.graph.add_block();
        let join_bb = self.graph.add_block();
        let res = self.graph.add_block_param(join_bb, ValType::I64);
        self.graph.set_term(*bb, Terminator::BranchIf {
            cond: b, then_bb: one_bb, then_args: vec![], else_bb: zero_bb, else_args: vec![],
        });
        let one = self.graph.push(one_bb, PrimOp::ConstI64 { value: 1 });
        self.graph.set_term(one_bb, Terminator::Jump { target: join_bb, args: vec![one] });
        let zero = self.graph.push(zero_bb, PrimOp::ConstI64 { value: 0 });
        self.graph.set_term(zero_bb, Terminator::Jump { target: join_bb, args: vec![zero] });
        *bb = join_bb;
        res
    }

    fn coerce_i64(&mut self, bb: &mut BlockId, v: ValueId) -> Result<ValueId, String> {
        match self.val_ty(v) {
            ValType::I64 => Ok(v),
            ValType::Bool => Ok(self.bool_to_i64(bb, v)),
            ValType::F64 => Ok(self.graph.push(*bb, PrimOp::F64ToInt { val: v })),
        }
    }

    fn coerce_f64(&mut self, bb: &mut BlockId, v: ValueId) -> ValueId {
        match self.val_ty(v) {
            ValType::F64 => v,
            ValType::I64 => self.graph.push(*bb, PrimOp::IntToF64 { val: v }),
            ValType::Bool => {
                let i = self.bool_to_i64(bb, v);
                self.graph.push(*bb, PrimOp::IntToF64 { val: i })
            }
        }
    }

    fn coerce_bool(&mut self, bb: BlockId, v: ValueId) -> ValueId {
        match self.val_ty(v) {
            ValType::Bool => v,
            ValType::I64 => {
                let z = self.graph.push(bb, PrimOp::ConstI64 { value: 0 });
                self.graph.push(bb, PrimOp::CmpI64 { pred: CmpPred::Ne, lhs: v, rhs: z })
            }
            ValType::F64 => {
                let z = self.graph.push(bb, PrimOp::ConstF64 { bits: 0.0f64.to_bits() });
                self.graph.push(bb, PrimOp::CmpF64 { pred: CmpPred::Ne, lhs: v, rhs: z })
            }
        }
    }

    /// Guard `|v| <= 2^53` so `IntToF64(v)` is strictly lossless vs CPython big-int/float ops.
    fn guard_exact_f64_int(&mut self, bb: &mut BlockId, v: ValueId) {
        let lo = self.graph.push(*bb, PrimOp::ConstI64 { value: -MAX_EXACT_F64_INT });
        let ok_lo = self.graph.push(*bb, PrimOp::CmpI64 { pred: CmpPred::Ge, lhs: v, rhs: lo });
        let chk_hi = self.graph.add_block();
        let deopt_bb = self.graph.add_block();
        let cont_bb = self.graph.add_block();
        self.graph.set_term(deopt_bb, Terminator::Deopt { reason: 1 });
        self.graph.set_term(*bb, Terminator::BranchIf {
            cond: ok_lo, then_bb: chk_hi, then_args: vec![], else_bb: deopt_bb, else_args: vec![],
        });
        let hi = self.graph.push(chk_hi, PrimOp::ConstI64 { value: MAX_EXACT_F64_INT });
        let ok_hi = self.graph.push(chk_hi, PrimOp::CmpI64 { pred: CmpPred::Le, lhs: v, rhs: hi });
        self.graph.set_term(chk_hi, Terminator::BranchIf {
            cond: ok_hi, then_bb: cont_bb, then_args: vec![], else_bb: deopt_bb, else_args: vec![],
        });
        *bb = cont_bb;
    }

    /// Guard `f.is_finite()` so `sin(inf)`/`cos(inf)` deopt to Python `ValueError`.
    fn guard_finite_f64(&mut self, bb: &mut BlockId, v: ValueId) {
        let abs_v = self.graph.push(*bb, PrimOp::AbsF64 { val: v });
        let inf = self.graph.push(*bb, PrimOp::ConstF64 { bits: f64::INFINITY.to_bits() });
        let ok = self.graph.push(*bb, PrimOp::CmpF64 { pred: CmpPred::Lt, lhs: abs_v, rhs: inf });
        let deopt_bb = self.graph.add_block();
        let cont_bb = self.graph.add_block();
        self.graph.set_term(deopt_bb, Terminator::Deopt { reason: 1 });
        self.graph.set_term(*bb, Terminator::BranchIf {
            cond: ok, then_bb: cont_bb, then_args: vec![], else_bb: deopt_bb, else_args: vec![],
        });
        *bb = cont_bb;
    }

    fn emit_bool_const(&mut self, bb: BlockId, val: bool) -> ValueId {
        let z = self.graph.push(bb, PrimOp::ConstI64 { value: 0 });
        let pred = if val { CmpPred::Eq } else { CmpPred::Ne };
        self.graph.push(bb, PrimOp::CmpI64 { pred, lhs: z, rhs: z })
    }

    fn push_py_const(&mut self, bb: BlockId, obj: *mut ffi::PyObject, frame: &mut Frame) -> Result<(), String> {
        if let Some(i) = island::unbox_i64_exact(obj) {
            let v = self.graph.push(bb, PrimOp::ConstI64 { value: i });
            frame.stack.push((StackShape::Val(ValType::I64), StackVals::One(v)));
            Ok(())
        } else if let Some(f) = island::unbox_f64_exact(obj) {
            let v = self.graph.push(bb, PrimOp::ConstF64 { bits: f.to_bits() });
            frame.stack.push((StackShape::Val(ValType::F64), StackVals::One(v)));
            Ok(())
        } else if let Some(b) = (self.is_bool_obj)(obj) {
            let v = self.emit_bool_const(bb, b);
            frame.stack.push((StackShape::Val(ValType::Bool), StackVals::One(v)));
            Ok(())
        } else if (self.is_none_obj)(obj) {
            frame.stack.push((StackShape::NoneConst, StackVals::None));
            Ok(())
        } else {
            Err("unsupported constant type".into())
        }
    }

    fn pop_val(frame: &mut Frame) -> Result<ValueId, String> {
        match frame.stack.pop().ok_or("stack underflow")? {
            (StackShape::Val(_), StackVals::One(v)) => Ok(v),
            _ => Err("expected scalar value on stack".into()),
        }
    }

    fn emit_binop(&mut self, bb: &mut BlockId, op: CanonBinOp, lhs: ValueId, rhs: ValueId) -> Result<ValueId, String> {
        if op == CanonBinOp::Unsupported { return Err("unsupported binary op".into()); }
        let (lt, rt) = (self.val_ty(lhs), self.val_ty(rhs));
        if matches!(op, CanonBinOp::BitAnd | CanonBinOp::BitOr | CanonBinOp::BitXor | CanonBinOp::LShift | CanonBinOp::RShift) {
            if lt == ValType::F64 || rt == ValType::F64 { return Err("bitwise op on float".into()); }
            if lt == ValType::Bool && rt == ValType::Bool && matches!(op, CanonBinOp::BitAnd | CanonBinOp::BitOr | CanonBinOp::BitXor) {
                return Err("bool-bool bitwise type".into());
            }
            let (li, ri) = (self.coerce_i64(bb, lhs)?, self.coerce_i64(bb, rhs)?);
            let p = match op {
                CanonBinOp::BitAnd => PrimOp::BitAndI64 { lhs: li, rhs: ri },
                CanonBinOp::BitOr => PrimOp::BitOrI64 { lhs: li, rhs: ri },
                CanonBinOp::BitXor => PrimOp::BitXorI64 { lhs: li, rhs: ri },
                CanonBinOp::LShift => PrimOp::ShlI64Ovf { lhs: li, rhs: ri },
                CanonBinOp::RShift => PrimOp::ShrI64 { lhs: li, rhs: ri },
                CanonBinOp::Add | CanonBinOp::Sub | CanonBinOp::Mul
                | CanonBinOp::TrueDiv | CanonBinOp::FloorDiv | CanonBinOp::Mod
                | CanonBinOp::Unsupported => unreachable!(),
            };
            return Ok(self.graph.push(*bb, p));
        }
        if op == CanonBinOp::TrueDiv {
            if lt != ValType::F64 && rt != ValType::F64 {
                let (li, ri) = (self.coerce_i64(bb, lhs)?, self.coerce_i64(bb, rhs)?);
                self.guard_exact_f64_int(bb, li);
                self.guard_exact_f64_int(bb, ri);
                let lf = self.graph.push(*bb, PrimOp::IntToF64 { val: li });
                let rf = self.graph.push(*bb, PrimOp::IntToF64 { val: ri });
                return Ok(self.graph.push(*bb, PrimOp::DivF64 { lhs: lf, rhs: rf }));
            }
            let (lf, rf) = (self.coerce_f64(bb, lhs), self.coerce_f64(bb, rhs));
            return Ok(self.graph.push(*bb, PrimOp::DivF64 { lhs: lf, rhs: rf }));
        }
        if lt == ValType::F64 || rt == ValType::F64 {
            let (lf, rf) = (self.coerce_f64(bb, lhs), self.coerce_f64(bb, rhs));
            let p = match op {
                CanonBinOp::Add => PrimOp::AddF64 { lhs: lf, rhs: rf },
                CanonBinOp::Sub => PrimOp::SubF64 { lhs: lf, rhs: rf },
                CanonBinOp::Mul => PrimOp::MulF64 { lhs: lf, rhs: rf },
                CanonBinOp::FloorDiv => PrimOp::FloorDivF64 { lhs: lf, rhs: rf },
                CanonBinOp::Mod => PrimOp::ModF64 { lhs: lf, rhs: rf },
                CanonBinOp::TrueDiv | CanonBinOp::BitAnd | CanonBinOp::BitOr
                | CanonBinOp::BitXor | CanonBinOp::LShift | CanonBinOp::RShift
                | CanonBinOp::Unsupported => unreachable!(),
            };
            return Ok(self.graph.push(*bb, p));
        }
        let (li, ri) = (self.coerce_i64(bb, lhs)?, self.coerce_i64(bb, rhs)?);
        let p = match op {
            CanonBinOp::Add => PrimOp::AddI64Ovf { lhs: li, rhs: ri },
            CanonBinOp::Sub => PrimOp::SubI64Ovf { lhs: li, rhs: ri },
            CanonBinOp::Mul => PrimOp::MulI64Ovf { lhs: li, rhs: ri },
            CanonBinOp::FloorDiv => PrimOp::FloorDivI64 { lhs: li, rhs: ri },
            CanonBinOp::Mod => PrimOp::ModI64 { lhs: li, rhs: ri },
            CanonBinOp::TrueDiv | CanonBinOp::BitAnd | CanonBinOp::BitOr
            | CanonBinOp::BitXor | CanonBinOp::LShift | CanonBinOp::RShift
            | CanonBinOp::Unsupported => unreachable!(),
        };
        Ok(self.graph.push(*bb, p))
    }

    fn emit_cmp(&mut self, bb: &mut BlockId, cmp: CanonCmp, lhs: ValueId, rhs: ValueId) -> Result<ValueId, String> {
        let pred = match cmp {
            CanonCmp::Lt => CmpPred::Lt, CanonCmp::Le => CmpPred::Le, CanonCmp::Eq => CmpPred::Eq,
            CanonCmp::Ne => CmpPred::Ne, CanonCmp::Gt => CmpPred::Gt, CanonCmp::Ge => CmpPred::Ge,
        };
        let (lt, rt) = (self.val_ty(lhs), self.val_ty(rhs));
        if lt == ValType::F64 || rt == ValType::F64 {
            let (lf, rf) = if lt != ValType::F64 {
                let li = self.coerce_i64(bb, lhs)?;
                self.guard_exact_f64_int(bb, li);
                (self.graph.push(*bb, PrimOp::IntToF64 { val: li }), rhs)
            } else if rt != ValType::F64 {
                let ri = self.coerce_i64(bb, rhs)?;
                self.guard_exact_f64_int(bb, ri);
                (lhs, self.graph.push(*bb, PrimOp::IntToF64 { val: ri }))
            } else {
                (lhs, rhs)
            };
            Ok(self.graph.push(*bb, PrimOp::CmpF64 { pred, lhs: lf, rhs: rf }))
        } else {
            let (li, ri) = (self.coerce_i64(bb, lhs)?, self.coerce_i64(bb, rhs)?);
            Ok(self.graph.push(*bb, PrimOp::CmpI64 { pred, lhs: li, rhs: ri }))
        }
    }

    fn resolve_global(&mut self, name_idx: u32) -> Result<StackShape, String> {
        let name = self.meta.name_at(name_idx).ok_or("global name OOB")?;
        self.watch_globals = true;
        let obj = match (self.dict_lookup)(self.globals_dict, name) {
            Some(o) => o,
            None => {
                self.watch_builtins = true;
                (self.dict_lookup)(self.builtins_dict, name).ok_or("global not found")?
            }
        };
        let p = obj as usize;
        if p == self.canon.abs_fn && p != 0 {
            Ok(StackShape::Builtin(BuiltinKind::Abs))
        } else if let Some(b) = island::classify_builtin(obj) {
            Ok(StackShape::Builtin(match b {
                island::BuiltinType::Int => BuiltinKind::Int,
                island::BuiltinType::Float => BuiltinKind::Float,
                island::BuiltinType::Range => BuiltinKind::Range,
            }))
        } else if p == self.canon.math_mod && p != 0 {
            self.watch_math = true;
            Ok(StackShape::MathMod)
        } else {
            Err("unsupported global object".into())
        }
    }

    fn emit_call(&mut self, bb: &mut BlockId, argc: u32, frame: &mut Frame) -> Result<(), String> {
        let n = argc as usize;
        if frame.stack.len() < n + 1 { return Err("call stack underflow".into()); }
        let mut args = Vec::with_capacity(n);
        for _ in 0..n {
            args.push(Self::pop_val(frame)?);
        }
        args.reverse();
        let top = frame.stack.pop().ok_or("call target underflow")?;
        let (callee_shape, _) = if matches!(top.0, StackShape::Null) {
            frame.stack.pop().ok_or("call target underflow after NULL")?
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
                    ValType::I64 => self.graph.push(*bb, PrimOp::AbsI64Ovf { val: x }),
                    ValType::F64 => self.graph.push(*bb, PrimOp::AbsF64 { val: x }),
                    ValType::Bool => self.bool_to_i64(bb, x),
                };
                frame.stack.push((StackShape::Val(self.val_ty(res)), StackVals::One(res)));
            }
            StackShape::Builtin(BuiltinKind::Int) if n == 1 => {
                let res = self.coerce_i64(bb, args[0])?;
                frame.stack.push((StackShape::Val(ValType::I64), StackVals::One(res)));
            }
            StackShape::Builtin(BuiltinKind::Float) if n == 1 => {
                let res = self.coerce_f64(bb, args[0]);
                frame.stack.push((StackShape::Val(ValType::F64), StackVals::One(res)));
            }
            StackShape::Builtin(BuiltinKind::Range) if (1..=3).contains(&n) => {
                for &a in &args {
                    if !matches!(self.val_ty(a), ValType::I64 | ValType::Bool) {
                        return Err("range() requires int args".into());
                    }
                }
                let (start, stop, step) = match n {
                    1 => (
                        self.graph.push(*bb, PrimOp::ConstI64 { value: 0 }),
                        self.coerce_i64(bb, args[0])?,
                        self.graph.push(*bb, PrimOp::ConstI64 { value: 1 }),
                    ),
                    2 => (
                        self.coerce_i64(bb, args[0])?,
                        self.coerce_i64(bb, args[1])?,
                        self.graph.push(*bb, PrimOp::ConstI64 { value: 1 }),
                    ),
                    _ => (self.coerce_i64(bb, args[0])?, self.coerce_i64(bb, args[1])?, self.coerce_i64(bb, args[2])?),
                };
                frame.stack.push((StackShape::RangeObj, StackVals::Three(start, stop, step)));
            }
            StackShape::MathFn(MathFn::Hypot) if n == 2 => {
                let lf = self.coerce_f64(bb, args[0]);
                let rf = self.coerce_f64(bb, args[1]);
                let res = self.graph.push(*bb, PrimOp::LibmBinary { func: Libm2::Hypot, lhs: lf, rhs: rf });
                frame.stack.push((StackShape::Val(ValType::F64), StackVals::One(res)));
            }
            StackShape::MathFn(mf) if n == 1 => {
                let x = self.coerce_f64(bb, args[0]);
                let func = match mf {
                    MathFn::Sqrt => Libm1::Sqrt,
                    MathFn::Sin => { self.guard_finite_f64(bb, x); Libm1::Sin }
                    MathFn::Cos => { self.guard_finite_f64(bb, x); Libm1::Cos }
                    MathFn::Fabs => Libm1::Fabs,
                    MathFn::Floor => Libm1::Floor,
                    MathFn::Ceil => Libm1::Ceil,
                    MathFn::Hypot => unreachable!(),
                };
                let fval = self.graph.push(*bb, PrimOp::LibmUnary { func, val: x });
                let res = if matches!(mf, MathFn::Floor | MathFn::Ceil) {
                    self.graph.push(*bb, PrimOp::F64ToInt { val: fval })
                } else {
                    fval
                };
                frame.stack.push((StackShape::Val(self.val_ty(res)), StackVals::One(res)));
            }
            StackShape::Val(_) | StackShape::NoneConst | StackShape::Builtin(_)
            | StackShape::MathMod | StackShape::MathFn(_) | StackShape::RangeObj
            | StackShape::RangeIter | StackShape::IterTag | StackShape::Null | StackShape::Tuple2(..) => {
                return Err("unsupported call target or arity".into());
            }
        }
        Ok(())
    }

    fn record_ret(&mut self, rk: RetKind) -> Result<(), String> {
        if self.ret_kind.replace(rk).is_some_and(|prev| prev != rk) {
            return Err("inconsistent return shape".into());
        }
        Ok(())
    }

    fn process_block(&mut self, start_pc: usize, shape: &FrameShape, start_bb: BlockId) -> Result<(), String> {
        let params: Vec<ValueId> = self.graph.blocks[start_bb].params.iter().map(|&(v, _)| v).collect();
        let mut frame = Frame::from_block_params(shape, &params);
        let mut bb = start_bb;
        if self.backedge_targets[start_pc] {
            self.graph.push_void(bb, PrimOp::SafepointPoll {});
        }
        let mut pc = start_pc;
        while pc < self.insns.len() {
            if pc != start_pc && self.backedge_targets[pc] {
                let (tgt, args) = self.enqueue_edge(bb, pc, &frame)?;
                self.graph.set_term(bb, Terminator::Jump { target: tgt, args });
                return Ok(());
            }
            let ins = self.insns[pc];
            let next_pc = pc + 1;
            match ins.op {
                CanonicalOp::Nop => {}
                CanonicalOp::LoadFast(idx) => {
                    let v = *frame.locals.get(usize::from(idx)).ok_or("local OOB")?.as_ref().ok_or("uninit local")?;
                    frame.stack.push((StackShape::Val(self.val_ty(v)), StackVals::One(v)));
                }
                CanonicalOp::LoadFastPair(a, b) => {
                    let va = *frame.locals.get(usize::from(a)).ok_or("local OOB")?.as_ref().ok_or("uninit local")?;
                    let vb = *frame.locals.get(usize::from(b)).ok_or("local OOB")?.as_ref().ok_or("uninit local")?;
                    frame.stack.push((StackShape::Val(self.val_ty(va)), StackVals::One(va)));
                    frame.stack.push((StackShape::Val(self.val_ty(vb)), StackVals::One(vb)));
                }
                CanonicalOp::StoreFast(idx) => {
                    let v = Self::pop_val(&mut frame)?;
                    *frame.locals.get_mut(usize::from(idx)).ok_or("local OOB")? = Some(v);
                }
                CanonicalOp::StoreFastPair(first, second) => {
                    let v1 = Self::pop_val(&mut frame)?;
                    let v2 = Self::pop_val(&mut frame)?;
                    *frame.locals.get_mut(usize::from(first)).ok_or("local OOB")? = Some(v1);
                    *frame.locals.get_mut(usize::from(second)).ok_or("local OOB")? = Some(v2);
                }
                CanonicalOp::StoreLoadFast(st, ld) => {
                    let v = Self::pop_val(&mut frame)?;
                    *frame.locals.get_mut(usize::from(st)).ok_or("local OOB")? = Some(v);
                    let lv = *frame.locals.get(usize::from(ld)).ok_or("local OOB")?.as_ref().ok_or("uninit local")?;
                    frame.stack.push((StackShape::Val(self.val_ty(lv)), StackVals::One(lv)));
                }
                CanonicalOp::LoadConst(idx) => {
                    let obj = self.meta.const_at(idx).ok_or("const OOB")?;
                    self.push_py_const(bb, obj, &mut frame)?;
                }
                CanonicalOp::LoadSmallInt(i) => {
                    let v = self.graph.push(bb, PrimOp::ConstI64 { value: i });
                    frame.stack.push((StackShape::Val(ValType::I64), StackVals::One(v)));
                }
                CanonicalOp::LoadObject(obj) => {
                    if obj.is_null() { return Err("null common constant".into()); }
                    self.push_py_const(bb, obj, &mut frame)?;
                }
                CanonicalOp::LoadGlobal { name_idx, push_null } => {
                    let gs = self.resolve_global(name_idx)?;
                    frame.stack.push((gs, StackVals::None));
                    if push_null { frame.stack.push((StackShape::Null, StackVals::None)); }
                }
                CanonicalOp::LoadAttr { name_idx, load_method } => {
                    let recv = frame.stack.pop().ok_or("LOAD_ATTR underflow")?;
                    if recv.0 != StackShape::MathMod { return Err("LOAD_ATTR non-math".into()); }
                    let name = self.meta.name_at(name_idx).ok_or("attr name OOB")?;
                    let attr = (self.dict_lookup)(self.canon.math_dict as *mut ffi::PyObject, name)
                        .ok_or("math attr missing")?;
                    let mf = MathFn::from_ptr(attr as usize, self.canon).ok_or("unsupported math attr")?;
                    frame.stack.push((StackShape::MathFn(mf), StackVals::None));
                    if load_method { frame.stack.push((StackShape::Null, StackVals::None)); }
                }
                CanonicalOp::BinaryOp(op) => {
                    let rhs = Self::pop_val(&mut frame)?;
                    let lhs = Self::pop_val(&mut frame)?;
                    let res = self.emit_binop(&mut bb, op, lhs, rhs)?;
                    frame.stack.push((StackShape::Val(self.val_ty(res)), StackVals::One(res)));
                }
                CanonicalOp::UnaryNeg => {
                    let v = Self::pop_val(&mut frame)?;
                    let res = match self.val_ty(v) {
                        ValType::F64 => self.graph.push(bb, PrimOp::NegF64 { val: v }),
                        ValType::I64 => self.graph.push(bb, PrimOp::NegI64Ovf { val: v }),
                        ValType::Bool => {
                            let i = self.bool_to_i64(&mut bb, v);
                            self.graph.push(bb, PrimOp::NegI64Ovf { val: i })
                        }
                    };
                    frame.stack.push((StackShape::Val(self.val_ty(res)), StackVals::One(res)));
                }
                CanonicalOp::UnaryInvert => {
                    let v = Self::pop_val(&mut frame)?;
                    if self.val_ty(v) == ValType::F64 { return Err("invert float".into()); }
                    let i = self.coerce_i64(&mut bb, v)?;
                    let res = self.graph.push(bb, PrimOp::BitNotI64 { val: i });
                    frame.stack.push((StackShape::Val(ValType::I64), StackVals::One(res)));
                }
                CanonicalOp::UnaryNot => {
                    let v = Self::pop_val(&mut frame)?;
                    let res = match self.val_ty(v) {
                        ValType::Bool => {
                            let z = self.graph.push(bb, PrimOp::ConstI64 { value: 0 });
                            let i = self.bool_to_i64(&mut bb, v);
                            self.graph.push(bb, PrimOp::CmpI64 { pred: CmpPred::Eq, lhs: i, rhs: z })
                        }
                        ValType::I64 => {
                            let z = self.graph.push(bb, PrimOp::ConstI64 { value: 0 });
                            self.graph.push(bb, PrimOp::CmpI64 { pred: CmpPred::Eq, lhs: v, rhs: z })
                        }
                        ValType::F64 => {
                            let z = self.graph.push(bb, PrimOp::ConstF64 { bits: 0.0f64.to_bits() });
                            self.graph.push(bb, PrimOp::CmpF64 { pred: CmpPred::Eq, lhs: v, rhs: z })
                        }
                    };
                    frame.stack.push((StackShape::Val(ValType::Bool), StackVals::One(res)));
                }
                CanonicalOp::CompareOp(cmp) => {
                    let rhs = Self::pop_val(&mut frame)?;
                    let lhs = Self::pop_val(&mut frame)?;
                    let res = self.emit_cmp(&mut bb, cmp, lhs, rhs)?;
                    frame.stack.push((StackShape::Val(ValType::Bool), StackVals::One(res)));
                }
                CanonicalOp::ToBool => {
                    let v = Self::pop_val(&mut frame)?;
                    let res = self.coerce_bool(bb, v);
                    frame.stack.push((StackShape::Val(ValType::Bool), StackVals::One(res)));
                }
                CanonicalOp::PopJumpIfFalse(off) | CanonicalOp::PopJumpIfTrue(off) => {
                    let tgt_pc = *self.offset_to_idx.get(&off).ok_or("bad branch target")?;
                    let v = Self::pop_val(&mut frame)?;
                    let cond = self.coerce_bool(bb, v);
                    let (t_bb, t_args) = self.enqueue_edge(bb, next_pc, &frame)?;
                    let (f_bb, f_args) = self.enqueue_edge(bb, tgt_pc, &frame)?;
                    let term = if matches!(ins.op, CanonicalOp::PopJumpIfFalse(_)) {
                        Terminator::BranchIf { cond, then_bb: t_bb, then_args: t_args, else_bb: f_bb, else_args: f_args }
                    } else {
                        Terminator::BranchIf { cond, then_bb: f_bb, then_args: f_args, else_bb: t_bb, else_args: t_args }
                    };
                    self.graph.set_term(bb, term);
                    return Ok(());
                }
                CanonicalOp::PopJumpIfNone(off) | CanonicalOp::PopJumpIfNotNone(off) => {
                    let tgt_pc = *self.offset_to_idx.get(&off).ok_or("bad none branch target")?;
                    let top = frame.stack.pop().ok_or("none jump underflow")?;
                    let is_none = matches!(top.0, StackShape::NoneConst);
                    let take = if matches!(ins.op, CanonicalOp::PopJumpIfNone(_)) { is_none } else { !is_none };
                    let dst = if take { tgt_pc } else { next_pc };
                    let (j_bb, j_args) = self.enqueue_edge(bb, dst, &frame)?;
                    self.graph.set_term(bb, Terminator::Jump { target: j_bb, args: j_args });
                    return Ok(());
                }
                CanonicalOp::Jump { target, .. } => {
                    let tgt_pc = *self.offset_to_idx.get(&target).ok_or("bad jump target")?;
                    let (j_bb, j_args) = self.enqueue_edge(bb, tgt_pc, &frame)?;
                    self.graph.set_term(bb, Terminator::Jump { target: j_bb, args: j_args });
                    return Ok(());
                }
                CanonicalOp::GetIter => {
                    let (sh, sv) = frame.stack.pop().ok_or("GET_ITER underflow")?;
                    if sh != StackShape::RangeObj { return Err("non-range iterator".into()); }
                    frame.stack.push((StackShape::RangeIter, sv));
                    for _ in 1..island::abi_layout().iter_stack_slots {
                        frame.stack.push((StackShape::IterTag, StackVals::None));
                    }
                }
                CanonicalOp::ForIter { target } => {
                    let exhaust_pc = *self.offset_to_idx.get(&target).ok_or("bad FOR_ITER target")?;
                    let extra = island::abi_layout().iter_stack_slots as usize - 1;
                    if frame.stack.len() < extra + 1 { return Err("FOR_ITER underflow".into()); }
                    let iter_pos = frame.stack.len() - 1 - extra;
                    let (StackShape::RangeIter, StackVals::Three(cur, stop, step)) = frame.stack[iter_pos] else {
                        return Err("FOR_ITER non-range".into());
                    };
                    let zero = self.graph.push(bb, PrimOp::ConstI64 { value: 0 });
                    let step_pos = self.graph.push(bb, PrimOp::CmpI64 { pred: CmpPred::Gt, lhs: step, rhs: zero });
                    let pos_bb = self.graph.add_block();
                    let neg_chk_bb = self.graph.add_block();
                    let neg_bb = self.graph.add_block();
                    let deopt_bb = self.graph.add_block();
                    let body_pre = self.graph.add_block();
                    self.graph.set_term(deopt_bb, Terminator::Deopt { reason: 1 });
                    self.graph.set_term(bb, Terminator::BranchIf {
                        cond: step_pos, then_bb: pos_bb, then_args: vec![], else_bb: neg_chk_bb, else_args: vec![],
                    });
                    let lt = self.graph.push(pos_bb, PrimOp::CmpI64 { pred: CmpPred::Lt, lhs: cur, rhs: stop });
                    let step_neg = self.graph.push(neg_chk_bb, PrimOp::CmpI64 { pred: CmpPred::Lt, lhs: step, rhs: zero });
                    self.graph.set_term(neg_chk_bb, Terminator::BranchIf {
                        cond: step_neg, then_bb: neg_bb, then_args: vec![], else_bb: deopt_bb, else_args: vec![],
                    });
                    let gt = self.graph.push(neg_bb, PrimOp::CmpI64 { pred: CmpPred::Gt, lhs: cur, rhs: stop });

                    let mut ex_frame = frame.clone();
                    let mut ex_bb_tmp = self.graph.add_block();
                    let ex_dummy = self.graph.push(ex_bb_tmp, PrimOp::ConstI64 { value: 0 });
                    ex_frame.stack.push((StackShape::Val(ValType::I64), StackVals::One(ex_dummy)));
                    let (ex_tgt, ex_args) = self.enqueue_edge(ex_bb_tmp, exhaust_pc, &ex_frame)?;
                    self.graph.set_term(ex_bb_tmp, Terminator::Jump { target: ex_tgt, args: ex_args });

                    let next_cur = self.graph.push(body_pre, PrimOp::AddI64Ovf { lhs: cur, rhs: step });
                    let mut body_frame = frame.clone();
                    body_frame.stack[iter_pos].1 = StackVals::Three(next_cur, stop, step);
                    body_frame.stack.push((StackShape::Val(ValType::I64), StackVals::One(cur)));
                    let (bd_tgt, bd_args) = self.enqueue_edge(body_pre, next_pc, &body_frame)?;
                    self.graph.set_term(body_pre, Terminator::Jump { target: bd_tgt, args: bd_args });

                    self.graph.set_term(pos_bb, Terminator::BranchIf {
                        cond: lt, then_bb: body_pre, then_args: vec![], else_bb: ex_bb_tmp, else_args: vec![],
                    });
                    self.graph.set_term(neg_bb, Terminator::BranchIf {
                        cond: gt, then_bb: body_pre, then_args: vec![], else_bb: ex_bb_tmp, else_args: vec![],
                    });
                    let _ = &mut ex_bb_tmp;
                    return Ok(());
                }
                CanonicalOp::EndFor => {
                    let _ = frame.stack.pop().ok_or("END_FOR underflow")?;
                }
                CanonicalOp::PopIter => {
                    let slots = island::abi_layout().iter_stack_slots as usize;
                    for _ in 0..slots {
                        let _ = frame.stack.pop().ok_or("POP_ITER underflow")?;
                    }
                }
                CanonicalOp::PopTop => {
                    let _ = frame.stack.pop().ok_or("POP_TOP underflow")?;
                }
                CanonicalOp::PushNull => {
                    frame.stack.push((StackShape::Null, StackVals::None));
                }
                CanonicalOp::Copy(d) => {
                    let k = d as usize;
                    if k == 0 || k > frame.stack.len() { return Err("COPY OOB".into()); }
                    let item = frame.stack[frame.stack.len() - k].clone();
                    frame.stack.push(item);
                }
                CanonicalOp::Swap(d) => {
                    let k = d as usize;
                    let len = frame.stack.len();
                    if k == 0 || k > len { return Err("SWAP OOB".into()); }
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
                    let top = frame.stack.pop().ok_or("RETURN_VALUE underflow")?;
                    if !frame.stack.is_empty() { return Err("non-empty stack on return".into()); }
                    match top {
                        (StackShape::Val(t), StackVals::One(v)) => {
                            self.record_ret(RetKind::Scalar(t))?;
                            self.graph.set_term(bb, Terminator::Return(v));
                        }
                        (StackShape::Tuple2(a_t, b_t), StackVals::Two(a, b)) => {
                            self.record_ret(RetKind::Pair(a_t, b_t))?;
                            self.graph.set_term(bb, Terminator::ReturnPair(a, b));
                        }
                        _ => return Err("unsupported return shape".into()),
                    }
                    return Ok(());
                }
                CanonicalOp::BuildTuple(_) | CanonicalOp::Unsupported(_) => {
                    return Err(format!("unsupported op {:?}", ins.op));
                }
            }
            pc = next_pc;
        }
        Err("fell off end of bytecode".into())
    }
}

/// Fast structural pre-filter rejecting non-scalar code before patching `vectorcall`.
pub fn is_scalar_candidate(meta: &CodeMeta<'_>) -> bool {
    if meta.kwonlyargcount != 0
        || meta.argcount > 8
        || meta.nlocals > 32
        || (meta.flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) != 0
        || meta.code_len == 0
    {
        return false;
    }
    let (mut count, mut prev_global) = (0usize, false);
    for item in island::decode_code(meta) {
        let Ok(ins) = item else { return false; };
        count += 1;
        if count > MAX_INSNS { return false; }
        match ins.op {
            CanonicalOp::Unsupported(_) => return false,
            CanonicalOp::BuildTuple(n) if n != 2 => return false,
            CanonicalOp::LoadAttr { .. } if !prev_global => return false,
            CanonicalOp::Nop => continue,
            CanonicalOp::LoadGlobal { .. } => { prev_global = true; continue; }
            CanonicalOp::LoadFast(_) | CanonicalOp::LoadFastPair(..)
            | CanonicalOp::StoreFast(_) | CanonicalOp::StoreFastPair(..)
            | CanonicalOp::StoreLoadFast(..) | CanonicalOp::LoadConst(_)
            | CanonicalOp::LoadSmallInt(_) | CanonicalOp::LoadObject(_)
            | CanonicalOp::LoadAttr { .. } | CanonicalOp::BinaryOp(_)
            | CanonicalOp::UnaryNeg | CanonicalOp::UnaryInvert | CanonicalOp::UnaryNot
            | CanonicalOp::CompareOp(_) | CanonicalOp::ToBool
            | CanonicalOp::PopJumpIfFalse(_) | CanonicalOp::PopJumpIfTrue(_)
            | CanonicalOp::PopJumpIfNone(_) | CanonicalOp::PopJumpIfNotNone(_)
            | CanonicalOp::Jump { .. } | CanonicalOp::GetIter | CanonicalOp::ForIter { .. }
            | CanonicalOp::EndFor | CanonicalOp::PopIter | CanonicalOp::PopTop
            | CanonicalOp::PushNull | CanonicalOp::Copy(_) | CanonicalOp::Swap(_)
            | CanonicalOp::Call(_) | CanonicalOp::BuildTuple(_) | CanonicalOp::ReturnValue => {}
        }
        prev_global = false;
    }
    true
}

/// Lift a plain Python function specialized for `arg_types` into a verified [`PrimGraph`].
#[allow(clippy::too_many_arguments)]
pub fn lift_function<'py>(
    py: Python<'py>,
    meta: &CodeMeta<'py>,
    globals_dict: *mut ffi::PyObject,
    builtins_dict: *mut ffi::PyObject,
    arg_types: &[ValType],
    canon: &CanonicalBuiltins,
    dict_lookup: &dyn Fn(*mut ffi::PyObject, *mut ffi::PyObject) -> Option<*mut ffi::PyObject>,
    is_bool_obj: &dyn Fn(*mut ffi::PyObject) -> Option<bool>,
    is_none_obj: &dyn Fn(*mut ffi::PyObject) -> bool,
) -> Result<LiftedFn, String> {
    if meta.kwonlyargcount != 0
        || meta.argcount != arg_types.len()
        || arg_types.len() > 8
        || meta.nlocals > 32
        || (meta.flags & (CO_VARARGS | CO_VARKEYWORDS | CO_GENERATOR | CO_COROUTINE | CO_ASYNC_GENERATOR)) != 0
    {
        return Err("unsupported signature or flags".into());
    }
    let mut insns = Vec::new();
    let mut offset_to_idx = BTreeMap::new();
    for item in island::decode_code(meta) {
        let ins = item.map_err(str::to_owned)?;
        if insns.len() >= MAX_INSNS { return Err("bytecode too large".into()); }
        offset_to_idx.insert(ins.offset, insns.len());
        insns.push(ins);
    }
    if insns.is_empty() { return Err("empty bytecode".into()); }
    let mut backedge_targets = vec![false; insns.len()];
    for (i, ins) in insns.iter().enumerate() {
        let tgt_off = if let CanonicalOp::Jump { target, is_backward: true } = ins.op {
            Some(target)
        } else if matches!(ins.op, CanonicalOp::ForIter { .. }) {
            Some(ins.offset)
        } else {
            None
        };
        if let Some(off) = tgt_off && let Some(&ti) = offset_to_idx.get(&off) && ti <= i {
            backedge_targets[ti] = true;
        }
    }

    let mut graph = PrimGraph::new(arg_types.to_vec());
    let entry = graph.entry;
    let start_bb = graph.add_block();
    let mut entry_args = Vec::with_capacity(arg_types.len());
    let mut entry_shape_locals = vec![LocalShape::Uninit; meta.nlocals];
    for (i, &ty) in arg_types.iter().enumerate() {
        entry_args.push(graph.push(entry, PrimOp::Param { index: i as u16 }));
        graph.add_block_param(start_bb, ty);
        entry_shape_locals[i] = LocalShape::Val(ty);
    }
    graph.set_term(entry, Terminator::Jump { target: start_bb, args: entry_args });
    let entry_shape = FrameShape { locals: entry_shape_locals, stack: Vec::new() };
    let mut states_per_pc = vec![0usize; insns.len()];
    states_per_pc[0] = 1;
    let mut blocks_by_key = BTreeMap::new();
    blocks_by_key.insert((0, entry_shape.clone()), start_bb);
    let mut worklist = VecDeque::new();
    worklist.push_back((0usize, entry_shape, start_bb));

    let mut ctx = LiftCtx {
        meta, insns, offset_to_idx, backedge_targets, globals_dict, builtins_dict, canon,
        dict_lookup, is_bool_obj, is_none_obj, graph, blocks_by_key, states_per_pc,
        worklist, watch_globals: false, watch_builtins: false, watch_math: false,
        ret_kind: None,
    };
    while let Some((pc, shape, bb)) = ctx.worklist.pop_front() {
        ctx.process_block(pc, &shape, bb)?;
    }
    let ret_kind = ctx.ret_kind.ok_or("no reachable return")?;
    let _ = py;
    verify_graph(&ctx.graph).map_err(|e| format!("verify_graph: {e:?}"))?;
    Ok(LiftedFn {
        graph: ctx.graph,
        ret_kind,
        param_types: arg_types.to_vec(),
        watch_globals: ctx.watch_globals,
        watch_builtins: ctx.watch_builtins,
        watch_math: ctx.watch_math,
        guards_in_loop: 0,
    })
}
