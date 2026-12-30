// SPDX-License-Identifier: MIT
//! Version-agnostic CFG/SSA lifter from `island::CanonicalInstr` to verified `PrimGraph`.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use pyo3::ffi;
use pyo3::{Py, PyAny, Python};
use v16_ir::{
    BinaryOp, BlockId, CmpPred, Math1, Math2, PrimGraph, PrimOp, Terminator, UnaryOp, ValType,
    ValueId, guards_in_loops, verify_graph,
};

use crate::island::{self, BuiltinKind, CanonicalInstr, CanonicalOp, CodeMeta, FnInfo, PyScalar};

type PyObj = ffi::PyObject;

const MAX_STATES_PER_PC: usize = 4;
const MAX_EXACT_F64_INT: i64 = 1i64 << 53;

/// Monotonic dict/key version counter with push-rehook waiters for blocked functions.
#[derive(Debug, Default)]
pub struct WatchedEpoch {
    seq: AtomicU64,
    waiters: Mutex<Vec<(usize, u64)>>,
}

impl WatchedEpoch {
    #[inline]
    pub fn load(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    pub fn wait_if_eq(&self, expected: u64, waiter: (usize, u64)) -> bool {
        let mut w = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        if self.seq.load(Ordering::Acquire) != expected {
            return false;
        }
        if !w.contains(&waiter) {
            w.push(waiter);
        }
        true
    }

    pub fn bump(&self) -> Vec<(usize, u64)> {
        let mut w = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        self.seq.fetch_add(1, Ordering::Release);
        std::mem::take(&mut *w)
    }
}

/// Single authority mapping stdlib `math.*` attributes to `v16_ir::{Math1, Math2}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathOp {
    Unary(Math1),
    Binary(Math2),
}

impl MathOp {
    pub const fn attr_name(self) -> &'static str {
        match self {
            Self::Unary(m) => m.name(),
            Self::Binary(m) => m.name(),
        }
    }
}

pub const MATH_OPS: [MathOp; 7] = [
    MathOp::Unary(Math1::Sqrt),
    MathOp::Unary(Math1::Sin),
    MathOp::Unary(Math1::Cos),
    MathOp::Unary(Math1::Fabs),
    MathOp::Unary(Math1::Floor),
    MathOp::Unary(Math1::Ceil),
    MathOp::Binary(Math2::Hypot),
];

#[derive(Debug, Clone)]
pub enum LiftErr {
    BudgetExhausted(&'static str),
    UnsupportedExceptionTable,
    UnsupportedGlobal {
        reason: String,
        watched_epochs: Vec<(Arc<WatchedEpoch>, u64)>,
    },
    UnsupportedArgTypes(String),
    Structural(String),
}

impl LiftErr {
    pub fn message(&self) -> &str {
        match self {
            Self::BudgetExhausted(m) => m,
            Self::UnsupportedExceptionTable => {
                "unsupported exception table (non-empty co_exceptiontable)"
            }
            Self::UnsupportedGlobal { reason, .. }
            | Self::UnsupportedArgTypes(reason)
            | Self::Structural(reason) => reason,
        }
    }
}

fn s_err(msg: &str) -> LiftErr {
    LiftErr::Structural(msg.into())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetKind {
    Scalar(ValType),
    Pair(ValType, ValType),
}

#[derive(Debug, Default)]
pub struct CanonicalBuiltins {
    pub abs_fn: Option<Py<PyAny>>,
    pub math_mod: Option<Py<PyAny>>,
    pub math_dict: Option<Py<PyAny>>,
    pub math_funcs: [Option<Py<PyAny>>; MATH_OPS.len()],
}

impl CanonicalBuiltins {
    fn raw_ptr(obj: &Option<Py<PyAny>>) -> *mut PyObj {
        obj.as_ref().map_or(std::ptr::null_mut(), Py::as_ptr)
    }

    fn is_obj(obj: &Option<Py<PyAny>>, raw: *mut PyObj) -> bool {
        !raw.is_null() && Self::raw_ptr(obj) == raw
    }

    fn math_idx(&self, raw: *mut PyObj) -> Option<u8> {
        self.math_funcs
            .iter()
            .position(|o| Self::is_obj(o, raw))
            .map(|i| i as u8)
    }
}

pub struct LiftedFn {
    pub graph: PrimGraph,
    pub ret_kind: RetKind,
    pub epoch_checks: Vec<(Arc<WatchedEpoch>, u64)>,
    pub guards_in_loop: u64,
    pub has_safepoint: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StaticSlot {
    NoneConst,
    Builtin(BuiltinKind),
    MathMod,
    MathFn(u8),
    IterTag,
    Null,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Step<T> {
    Const(i64),
    Dyn(T),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Slot<T> {
    Val(T),
    Tuple2(T, T),
    RangeObj(T, T, Step<T>),
    RangeIter(T, T, Step<T>),
    Static(StaticSlot),
}

type StackSlot = Slot<ValueId>;

impl<T: Copy> Slot<T> {
    const NULL: Self = Self::Static(StaticSlot::Null);

    fn map<U>(self, mut f: impl FnMut(T) -> U) -> Slot<U> {
        let ms = |s, f: &mut dyn FnMut(T) -> U| match s {
            Step::Const(k) => Step::Const(k),
            Step::Dyn(v) => Step::Dyn(f(v)),
        };
        match self {
            Self::Val(a) => Slot::Val(f(a)),
            Self::Tuple2(a, b) => Slot::Tuple2(f(a), f(b)),
            Self::RangeObj(a, b, s) => Slot::RangeObj(f(a), f(b), ms(s, &mut f)),
            Self::RangeIter(a, b, s) => Slot::RangeIter(f(a), f(b), ms(s, &mut f)),
            Self::Static(s) => Slot::Static(s),
        }
    }

    fn push_into(self, out: &mut Vec<T>) {
        match self {
            Self::Val(a) => out.push(a),
            Self::Tuple2(a, b) => out.extend([a, b]),
            Self::RangeObj(a, b, s) | Self::RangeIter(a, b, s) => {
                out.extend([a, b]);
                if let Step::Dyn(c) = s {
                    out.push(c);
                }
            }
            Self::Static(_) => {}
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Frame<T> {
    locals: Vec<Option<T>>,
    stack: Vec<Slot<T>>,
}

type FrameShape = Frame<ValType>;

impl<T: Copy> Frame<T> {
    fn map<U>(&self, mut f: impl FnMut(T) -> U) -> Frame<U> {
        Frame {
            locals: self.locals.iter().map(|o| o.map(&mut f)).collect(),
            stack: self.stack.iter().map(|s| s.map(&mut f)).collect(),
        }
    }

    fn values(&self) -> Vec<T> {
        let mut out: Vec<T> = self.locals.iter().flatten().copied().collect();
        for &slot in &self.stack {
            slot.push_into(&mut out);
        }
        out
    }
}

impl Frame<ValueId> {
    fn from_block_params(shape: &FrameShape, params: &[ValueId]) -> Self {
        let mut it = params.iter().copied();
        shape.map(|_| it.next().expect("block param"))
    }

    fn push_val(&mut self, v: ValueId) {
        self.stack.push(StackSlot::Val(v));
    }

    fn push_with_null(&mut self, slot: StackSlot, null_flag: bool) {
        self.stack.push(slot);
        if null_flag {
            self.stack.push(StackSlot::NULL);
        }
    }

    fn pop_slot(&mut self, what: &str) -> Result<StackSlot, LiftErr> {
        self.stack.pop().ok_or_else(|| s_err(what))
    }

    fn pop_val(&mut self) -> Result<ValueId, LiftErr> {
        if let StackSlot::Val(v) = self.pop_slot("stack underflow")? {
            Ok(v)
        } else {
            Err(LiftErr::UnsupportedArgTypes("expected scalar value".into()))
        }
    }

    fn load_local(&self, idx: u16) -> Result<ValueId, LiftErr> {
        self.locals
            .get(usize::from(idx))
            .copied()
            .flatten()
            .ok_or_else(|| s_err("local OOB or uninit"))
    }

    fn stack_idx(&self, d: u32, what: &str) -> Result<usize, LiftErr> {
        let k = d as usize;
        self.stack
            .len()
            .checked_sub(k)
            .filter(|_| k > 0)
            .ok_or_else(|| s_err(what))
    }

    fn store_local(&mut self, idx: u16, v: ValueId) -> Result<(), LiftErr> {
        *self
            .locals
            .get_mut(usize::from(idx))
            .ok_or_else(|| s_err("local OOB"))? = Some(v);
        Ok(())
    }
}

pub type WatchFn = fn(*mut PyObj, *mut PyObj) -> Result<(Arc<WatchedEpoch>, u64), String>;

struct LoopInfo {
    end_pc: usize,
    fwd_preds: usize,
    assignments: Vec<u64>,
}

impl LoopInfo {
    fn is_assigned(&self, slot: usize) -> bool {
        slot / 64 < self.assignments.len()
            && (self.assignments[slot / 64] & (1u64 << (slot % 64))) != 0
    }
}

struct BytecodeAnalysis {
    live_in: Vec<u64>,
    live_words: usize,
    fwd_preds: Vec<usize>,
    loops: BTreeMap<usize, LoopInfo>,
}

impl BytecodeAnalysis {
    fn is_live(&self, pc: usize, slot: usize) -> bool {
        self.live_words > 0
            && (self.live_in[pc * self.live_words + slot / 64] & (1u64 << (slot % 64))) != 0
    }
}

// Ref: V8 Maglev (v8/src/maglev/maglev-graph-builder.cc) — skip loop-header block params for invariant locals via LoopInfo.assignments
type Pin = (usize, usize, usize, ValueId);

struct LiftCtx<'a, 'py> {
    py: Python<'py>,
    meta: &'a CodeMeta<'py>,
    insns: Vec<CanonicalInstr>,
    offset_to_idx: BTreeMap<u32, usize>,
    analysis: BytecodeAnalysis,
    const_i64s: BTreeMap<ValueId, i64>,
    globals_dict: *mut PyObj,
    builtins_dict: *mut PyObj,
    canon: &'a CanonicalBuiltins,
    watch_key: Option<WatchFn>,
    graph: PrimGraph,
    blocks_by_key: BTreeMap<(usize, FrameShape), Vec<BlockId>>,
    header_pins: BTreeMap<BlockId, Vec<Pin>>,
    states_per_pc: Vec<usize>,
    worklist: VecDeque<(usize, FrameShape, BlockId)>,
    watched_epochs: Vec<(Arc<WatchedEpoch>, u64)>,
    ret_kind: Option<RetKind>,
}

impl<'a, 'py> LiftCtx<'a, 'py> {
    fn val_ty(&self, v: ValueId) -> ValType {
        self.graph.value_types[v]
    }

    fn pc_of(&self, offset: u32) -> Result<usize, LiftErr> {
        self.offset_to_idx
            .get(&offset)
            .copied()
            .ok_or_else(|| s_err("bad branch target"))
    }

    fn watch_dict_key(
        &mut self,
        dict: *mut PyObj,
        key: *mut PyObj,
    ) -> Result<Option<(Arc<WatchedEpoch>, u64)>, LiftErr> {
        let Some(hook) = self.watch_key else {
            return Ok(None);
        };
        let (ep, snap) = hook(dict, key).map_err(LiftErr::Structural)?;
        if let Some(existing) = self
            .watched_epochs
            .iter()
            .find(|(e, _)| Arc::ptr_eq(e, &ep))
        {
            return Ok(Some(existing.clone()));
        }
        self.watched_epochs.push((Arc::clone(&ep), snap));
        Ok(Some((ep, snap)))
    }

    fn is_loop_header(&self, pc: usize) -> bool {
        self.analysis.loops.contains_key(&pc)
            || matches!(self.insns[pc].op, CanonicalOp::ForIter(_))
    }

    fn is_block_start(&self, pc: usize) -> bool {
        self.is_loop_header(pc) || self.analysis.fwd_preds[pc] > 1
    }

    fn enqueue_edge(
        &mut self,
        pc: usize,
        frame: &Frame<ValueId>,
        caller_pins: &[Pin],
    ) -> Result<(BlockId, Vec<ValueId>), LiftErr> {
        if pc >= self.insns.len() {
            return Err(s_err("jump target out of bounds"));
        }
        let mut pruned = frame.clone();
        for (i, slot) in pruned.locals.iter_mut().enumerate() {
            if !self.analysis.is_live(pc, i) {
                *slot = None;
            }
        }
        let key = (pc, pruned.map(|v| self.val_ty(v)));
        if let Some(cands) = self.blocks_by_key.get(&key)
            && let Some(&bb) = cands.iter().find(|&&bb| {
                self.header_pins
                    .get(&bb)
                    .is_none_or(|ps| ps.iter().all(|&(_, _, i, v)| pruned.locals[i] == Some(v)))
            })
        {
            if let Some(ps) = self.header_pins.get(&bb) {
                for &(_, _, i, _) in ps {
                    pruned.locals[i] = None;
                }
            }
            return Ok((bb, pruned.values()));
        }
        if self.states_per_pc[pc] >= MAX_STATES_PER_PC {
            return Err(LiftErr::BudgetExhausted("state specialization cap"));
        }
        let mut pins: Vec<Pin> = caller_pins
            .iter()
            .copied()
            .filter(|&(h, end, i, v)| h <= pc && pc <= end && pruned.locals[i] == Some(v))
            .collect();
        if self.states_per_pc[pc] == 0
            && let Some(lp) = self.analysis.loops.get(&pc)
            && lp.fwd_preds == 1
        {
            for (i, slot) in pruned.locals.iter().enumerate() {
                if let Some(v) = *slot
                    && !lp.is_assigned(i)
                    && !pins.iter().any(|&(_, _, s, _)| s == i)
                {
                    pins.push((pc, lp.end_pc, i, v));
                }
            }
        }
        for &(_, _, i, _) in &pins {
            pruned.locals[i] = None;
        }
        self.states_per_pc[pc] += 1;
        let work_shape = pruned.map(|v| self.val_ty(v));
        let args = pruned.values();
        let bb = self.graph.add_block();
        for ty in work_shape.values() {
            self.graph.add_block_param(bb, ty);
        }
        if !pins.is_empty() {
            self.header_pins.insert(bb, pins);
        }
        self.blocks_by_key.entry(key).or_default().push(bb);
        self.worklist.push_back((pc, work_shape, bb));
        Ok((bb, args))
    }

    fn emit_jump(
        &mut self,
        bb: BlockId,
        pc: usize,
        frame: &Frame<ValueId>,
        pins: &[Pin],
    ) -> Result<(), LiftErr> {
        let (target, args) = self.enqueue_edge(pc, frame, pins)?;
        self.graph.set_term(bb, Terminator::Jump { target, args });
        Ok(())
    }

    fn branch_plain(&mut self, bb: BlockId, cond: ValueId, then_bb: BlockId, else_bb: BlockId) {
        self.graph.set_term(
            bb,
            Terminator::BranchIf {
                cond,
                then_bb,
                then_args: vec![],
                else_bb,
                else_args: vec![],
            },
        );
    }

    fn emit_guard(&mut self, bb: &mut BlockId, cond: ValueId) {
        let (deopt_bb, cont_bb) = (self.graph.add_block(), self.graph.add_block());
        self.graph
            .set_term(deopt_bb, Terminator::Deopt { reason: 1 });
        self.branch_plain(*bb, cond, cont_bb, deopt_bb);
        *bb = cont_bb;
    }

    fn coerce_i64(&mut self, bb: BlockId, v: ValueId) -> ValueId {
        if self.val_ty(v) == ValType::I64 {
            v
        } else {
            self.graph.cast(bb, ValType::I64, v)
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

    fn coerce_exact_f64(&mut self, bb: &mut BlockId, v: ValueId) -> ValueId {
        if self.val_ty(v) == ValType::F64 {
            return v;
        }
        let i = self.coerce_i64(*bb, v);
        for (pred, bound) in [
            (CmpPred::Ge, -MAX_EXACT_F64_INT),
            (CmpPred::Le, MAX_EXACT_F64_INT),
        ] {
            let b = self.graph.const_i64(*bb, bound);
            let ok = self.graph.compare(*bb, pred, i, b);
            self.emit_guard(bb, ok);
        }
        self.graph.cast(*bb, ValType::F64, i)
    }

    fn cmp_zero(&mut self, bb: BlockId, pred: CmpPred, v: ValueId) -> ValueId {
        let (x, z) = if self.val_ty(v) == ValType::F64 {
            (v, self.graph.const_f64(bb, 0.0))
        } else {
            (self.coerce_i64(bb, v), self.graph.const_i64(bb, 0))
        };
        self.graph.compare(bb, pred, x, z)
    }

    fn coerce_bool(&mut self, bb: BlockId, v: ValueId) -> ValueId {
        if self.val_ty(v) == ValType::Bool {
            v
        } else {
            self.cmp_zero(bb, CmpPred::Ne, v)
        }
    }

    fn scalar_slot(&mut self, bb: BlockId, s: PyScalar) -> StackSlot {
        match s {
            PyScalar::I64(i) => {
                let v = self.graph.const_i64(bb, i);
                self.const_i64s.insert(v, i);
                StackSlot::Val(v)
            }
            PyScalar::F64(f) => StackSlot::Val(self.graph.const_f64(bb, f)),
            PyScalar::Bool(b) => StackSlot::Val(self.graph.const_bool(bb, b)),
            PyScalar::None => StackSlot::Static(StaticSlot::NoneConst),
        }
    }

    fn push_py_const(
        &mut self,
        bb: BlockId,
        obj: Option<*mut PyObj>,
        frame: &mut Frame<ValueId>,
    ) -> Result<(), LiftErr> {
        let s = obj
            .and_then(island::unbox_scalar)
            .ok_or_else(|| s_err("unsupported constant"))?;
        frame.stack.push(self.scalar_slot(bb, s));
        Ok(())
    }

    fn emit_binop(
        &mut self,
        bb: &mut BlockId,
        bop: BinaryOp,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<ValueId, LiftErr> {
        use BinaryOp as B;
        let (lt, rt) = (self.val_ty(lhs), self.val_ty(rhs));
        if matches!(bop, B::BitAnd | B::BitOr | B::BitXor | B::Shl | B::Shr) {
            if lt == ValType::F64 || rt == ValType::F64 {
                return Err(LiftErr::UnsupportedArgTypes("bitwise op on float".into()));
            }
            if lt == ValType::Bool
                && rt == ValType::Bool
                && matches!(bop, B::BitAnd | B::BitOr | B::BitXor)
            {
                return Err(LiftErr::UnsupportedArgTypes("bool-bool bitwise".into()));
            }
            let (li, ri) = (self.coerce_i64(*bb, lhs), self.coerce_i64(*bb, rhs));
            return Ok(self.graph.binary(*bb, bop, li, ri));
        }
        let (l, r) = if bop == B::Div && lt != ValType::F64 && rt != ValType::F64 {
            (
                self.coerce_exact_f64(bb, lhs),
                self.coerce_exact_f64(bb, rhs),
            )
        } else if bop == B::Div || lt == ValType::F64 || rt == ValType::F64 {
            (self.coerce_f64(*bb, lhs), self.coerce_f64(*bb, rhs))
        } else {
            (self.coerce_i64(*bb, lhs), self.coerce_i64(*bb, rhs))
        };
        Ok(self.graph.binary(*bb, bop, l, r))
    }

    fn emit_cmp(&mut self, bb: &mut BlockId, pred: CmpPred, lhs: ValueId, rhs: ValueId) -> ValueId {
        let (l, r) = if self.val_ty(lhs) == ValType::F64 || self.val_ty(rhs) == ValType::F64 {
            (
                self.coerce_exact_f64(bb, lhs),
                self.coerce_exact_f64(bb, rhs),
            )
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
    ) -> Result<StackSlot, LiftErr> {
        let name = self
            .meta
            .name_at(name_idx)
            .ok_or_else(|| s_err("global OOB"))?;
        let mut fail_eps: Vec<(Arc<WatchedEpoch>, u64)> = self
            .watch_dict_key(self.globals_dict, name)?
            .into_iter()
            .collect();
        let obj = match island::dict_get_owned(self.py, self.globals_dict, name) {
            Some(o) => o,
            None => {
                if let Some(ep) = self.watch_dict_key(self.builtins_dict, name)? {
                    fail_eps.push(ep);
                }
                island::dict_get_owned(self.py, self.builtins_dict, name).ok_or_else(|| {
                    LiftErr::UnsupportedGlobal {
                        reason: "global not found".into(),
                        watched_epochs: fail_eps.clone(),
                    }
                })?
            }
        };
        let raw = obj.as_ptr();
        if CanonicalBuiltins::is_obj(&self.canon.abs_fn, raw) {
            Ok(StackSlot::Static(StaticSlot::Builtin(BuiltinKind::Abs)))
        } else if let Some(b) = island::classify_builtin(raw) {
            Ok(StackSlot::Static(StaticSlot::Builtin(b)))
        } else if CanonicalBuiltins::is_obj(&self.canon.math_mod, raw) {
            Ok(StackSlot::Static(StaticSlot::MathMod))
        } else if !push_null
            && let Some(s) = island::unbox_scalar(raw)
            && !matches!(s, PyScalar::None)
        {
            Ok(self.scalar_slot(bb, s))
        } else {
            Err(LiftErr::UnsupportedGlobal {
                reason: "unsupported global object".into(),
                watched_epochs: fail_eps,
            })
        }
    }

    fn emit_call(
        &mut self,
        bb: &mut BlockId,
        argc: u32,
        frame: &mut Frame<ValueId>,
    ) -> Result<(), LiftErr> {
        let mut args: Vec<_> = (0..argc)
            .map(|_| frame.pop_val())
            .collect::<Result<_, _>>()?;
        args.reverse();
        let top = frame.pop_slot("call target underflow")?;
        let callee = if top == StackSlot::NULL {
            frame.pop_slot("call target underflow")?
        } else {
            frame.stack.pop_if(|s| *s == StackSlot::NULL);
            top
        };
        let StackSlot::Static(target) = callee else {
            return Err(s_err("unsupported call target or arity"));
        };
        let slot = match target {
            StaticSlot::Builtin(b) => match (b, args.as_slice()) {
                (BuiltinKind::Abs, &[x]) => StackSlot::Val(if self.val_ty(x) == ValType::Bool {
                    self.graph.cast(*bb, ValType::I64, x)
                } else {
                    self.graph.unary(*bb, UnaryOp::Abs, x)
                }),
                (BuiltinKind::Int, &[x]) => StackSlot::Val(self.coerce_i64(*bb, x)),
                (BuiltinKind::Float, &[x]) => StackSlot::Val(self.coerce_f64(*bb, x)),
                (BuiltinKind::Range, xs @ (&[_] | &[_, _] | &[_, _, _])) => {
                    if xs.iter().any(|&a| self.val_ty(a) == ValType::F64) {
                        return Err(LiftErr::UnsupportedArgTypes("range() needs int".into()));
                    }
                    let (a, b, mut step) = match *xs {
                        [b] => (self.graph.const_i64(*bb, 0), b, Step::Const(1)),
                        [a, b] => (a, b, Step::Const(1)),
                        [a, b, s] => (a, b, Step::Dyn(self.coerce_i64(*bb, s))),
                        _ => unreachable!(),
                    };
                    if let Step::Dyn(si) = step {
                        if let Some(&k) = self.const_i64s.get(&si).filter(|&&k| k != 0) {
                            step = Step::Const(k);
                        } else {
                            let nz = self.cmp_zero(*bb, CmpPred::Ne, si);
                            self.emit_guard(bb, nz);
                        }
                    }
                    let (a, b) = (self.coerce_i64(*bb, a), self.coerce_i64(*bb, b));
                    StackSlot::RangeObj(a, b, step)
                }
                _ => return Err(s_err("unsupported builtin arity")),
            },
            StaticSlot::MathFn(idx) => {
                let res = match (MATH_OPS[usize::from(idx)], args.as_slice()) {
                    (MathOp::Binary(m2), &[a, b]) => {
                        let (lf, rf) = (self.coerce_f64(*bb, a), self.coerce_f64(*bb, b));
                        self.graph.binary(*bb, BinaryOp::Math(m2), lf, rf)
                    }
                    (MathOp::Unary(m1), &[raw]) => {
                        let int_round = matches!(m1, Math1::Floor | Math1::Ceil);
                        if int_round && self.val_ty(raw) != ValType::F64 {
                            self.coerce_i64(*bb, raw)
                        } else {
                            let x = self.coerce_f64(*bb, raw);
                            if matches!(m1, Math1::Sin | Math1::Cos) {
                                let av = self.graph.unary(*bb, UnaryOp::Abs, x);
                                let inf = self.graph.const_f64(*bb, f64::INFINITY);
                                let fin = self.graph.compare(*bb, CmpPred::Lt, av, inf);
                                self.emit_guard(bb, fin);
                            } else if m1 == Math1::Sqrt {
                                let zero = self.graph.const_f64(*bb, 0.0);
                                let non_neg = self.graph.compare(*bb, CmpPred::Ge, x, zero);
                                self.emit_guard(bb, non_neg);
                            }
                            let fv = self.graph.unary(*bb, UnaryOp::Math(m1), x);
                            if int_round {
                                self.graph.cast(*bb, ValType::I64, fv)
                            } else {
                                fv
                            }
                        }
                    }
                    _ => return Err(s_err("unsupported math arity")),
                };
                StackSlot::Val(res)
            }
            StaticSlot::NoneConst
            | StaticSlot::MathMod
            | StaticSlot::IterTag
            | StaticSlot::Null => {
                return Err(s_err("unsupported call target or arity"));
            }
        };
        frame.stack.push(slot);
        Ok(())
    }

    fn process_block(
        &mut self,
        start_pc: usize,
        shape: &FrameShape,
        start_bb: BlockId,
    ) -> Result<(), LiftErr> {
        use CanonicalOp as Op;
        let params: Vec<ValueId> = self.graph.blocks[start_bb]
            .params
            .iter()
            .map(|&(v, _)| v)
            .collect();
        let mut frame = Frame::from_block_params(shape, &params);
        let pins: Vec<Pin> = self.header_pins.get(&start_bb).cloned().unwrap_or_default();
        for &(_, _, i, v) in &pins {
            frame.locals[i] = Some(v);
        }
        let mut bb = start_bb;
        if self.is_loop_header(start_pc) {
            self.graph.safepoint(bb);
        }
        let mut pc = start_pc;
        while pc < self.insns.len() {
            if pc != start_pc && self.is_block_start(pc) {
                return self.emit_jump(bb, pc, &frame, &pins);
            }
            let (ins, next_pc) = (self.insns[pc], pc + 1);
            match ins.op {
                Op::Nop => {}
                Op::LoadFast(i) => frame.push_val(frame.load_local(i)?),
                Op::LoadFastPair(a, b) => {
                    frame.push_val(frame.load_local(a)?);
                    frame.push_val(frame.load_local(b)?);
                }
                Op::StoreFast(i) => {
                    let v = frame.pop_val()?;
                    frame.store_local(i, v)?;
                }
                Op::StoreFastPair(a, b) => {
                    let (v1, v2) = (frame.pop_val()?, frame.pop_val()?);
                    frame.store_local(a, v1)?;
                    frame.store_local(b, v2)?;
                }
                Op::StoreLoadFast(st, ld) => {
                    let v = frame.pop_val()?;
                    frame.store_local(st, v)?;
                    frame.push_val(frame.load_local(ld)?);
                }
                Op::LoadConst(idx) => {
                    self.push_py_const(bb, self.meta.const_at(idx), &mut frame)?
                }
                Op::LoadSmallInt(i) => {
                    let v = self.graph.const_i64(bb, i);
                    self.const_i64s.insert(v, i);
                    frame.push_val(v);
                }
                Op::LoadObject(obj) => self.push_py_const(bb, Some(obj), &mut frame)?,
                Op::LoadGlobal(name_idx, push_null) => {
                    let gs = self.resolve_global(bb, name_idx, push_null)?;
                    frame.push_with_null(gs, push_null);
                }
                Op::LoadAttr(name_idx, load_method) => {
                    if !matches!(
                        frame.pop_slot("LOAD_ATTR underflow")?,
                        StackSlot::Static(StaticSlot::MathMod)
                    ) {
                        return Err(s_err("LOAD_ATTR non-math"));
                    }
                    let name = self
                        .meta
                        .name_at(name_idx)
                        .ok_or_else(|| s_err("attr OOB"))?;
                    let md = CanonicalBuiltins::raw_ptr(&self.canon.math_dict);
                    let m_eps: Vec<(Arc<WatchedEpoch>, u64)> =
                        self.watch_dict_key(md, name)?.into_iter().collect();
                    let attr = island::dict_get_owned(self.py, md, name).ok_or_else(|| {
                        LiftErr::UnsupportedGlobal {
                            reason: "math attr missing".into(),
                            watched_epochs: m_eps.clone(),
                        }
                    })?;
                    let idx = self.canon.math_idx(attr.as_ptr()).ok_or_else(|| {
                        LiftErr::UnsupportedGlobal {
                            reason: "unsupported math attr".into(),
                            watched_epochs: m_eps,
                        }
                    })?;
                    frame.push_with_null(StackSlot::Static(StaticSlot::MathFn(idx)), load_method);
                }
                Op::BinaryOp(op) => {
                    let (rhs, lhs) = (frame.pop_val()?, frame.pop_val()?);
                    let res = self.emit_binop(&mut bb, op, lhs, rhs)?;
                    frame.push_val(res);
                }
                Op::UnaryNeg => {
                    let v = frame.pop_val()?;
                    let arg = if self.val_ty(v) == ValType::Bool {
                        self.coerce_i64(bb, v)
                    } else {
                        v
                    };
                    frame.push_val(self.graph.unary(bb, UnaryOp::Neg, arg));
                }
                Op::UnaryInvert => {
                    let v = frame.pop_val()?;
                    if self.val_ty(v) == ValType::F64 {
                        return Err(LiftErr::UnsupportedArgTypes("invert float".into()));
                    }
                    let i = self.coerce_i64(bb, v);
                    frame.push_val(self.graph.unary(bb, UnaryOp::BitNot, i));
                }
                Op::UnaryNot => {
                    let v = frame.pop_val()?;
                    frame.push_val(self.cmp_zero(bb, CmpPred::Eq, v));
                }
                Op::CompareOp(pred) => {
                    let (rhs, lhs) = (frame.pop_val()?, frame.pop_val()?);
                    let res = self.emit_cmp(&mut bb, pred, lhs, rhs);
                    frame.push_val(res);
                }
                Op::ToBool => {
                    let v = frame.pop_val()?;
                    frame.push_val(self.coerce_bool(bb, v));
                }
                Op::PopJumpIf(target, on_true) => {
                    let (tgt_pc, v) = (self.pc_of(target)?, frame.pop_val()?);
                    let cond = self.coerce_bool(bb, v);
                    let (t_pc, e_pc) = if on_true {
                        (tgt_pc, next_pc)
                    } else {
                        (next_pc, tgt_pc)
                    };
                    let (then_bb, then_args) = self.enqueue_edge(t_pc, &frame, &pins)?;
                    let (else_bb, else_args) = self.enqueue_edge(e_pc, &frame, &pins)?;
                    let term = Terminator::BranchIf {
                        cond,
                        then_bb,
                        then_args,
                        else_bb,
                        else_args,
                    };
                    self.graph.set_term(bb, term);
                    return Ok(());
                }
                Op::PopJumpNone(target, on_none) => {
                    let tgt_pc = self.pc_of(target)?;
                    let is_none = matches!(
                        frame.pop_slot("none jump underflow")?,
                        StackSlot::Static(StaticSlot::NoneConst)
                    );
                    let dst = if is_none == on_none { tgt_pc } else { next_pc };
                    return self.emit_jump(bb, dst, &frame, &pins);
                }
                Op::Jump(target, _) => {
                    let tgt = self.pc_of(target)?;
                    return self.emit_jump(bb, tgt, &frame, &pins);
                }
                Op::GetIter => {
                    let StackSlot::RangeObj(a, b, c) = frame.pop_slot("GET_ITER underflow")? else {
                        return Err(s_err("non-range iterator"));
                    };
                    frame.stack.push(StackSlot::RangeIter(a, b, c));
                    for _ in 1..island::abi_layout().iter_stack_slots {
                        frame.stack.push(StackSlot::Static(StaticSlot::IterTag));
                    }
                }
                Op::ForIter(target) => {
                    let exhaust_pc = self.pc_of(target)?;
                    let ipos =
                        frame.stack_idx(island::abi_layout().iter_stack_slots, "FOR_ITER")?;
                    let StackSlot::RangeIter(cur, stop, step) = frame.stack[ipos] else {
                        return Err(s_err("FOR_ITER non-range"));
                    };
                    let [body_pre, ex_tmp] = std::array::from_fn(|_| self.graph.add_block());
                    let step_v = match step {
                        Step::Const(k) => {
                            let pred = if k > 0 { CmpPred::Lt } else { CmpPred::Gt };
                            let cond = self.graph.compare(bb, pred, cur, stop);
                            self.branch_plain(bb, cond, body_pre, ex_tmp);
                            self.graph.const_i64(body_pre, k)
                        }
                        Step::Dyn(s) => {
                            let [pos_bb, neg_bb] = std::array::from_fn(|_| self.graph.add_block());
                            let step_pos = self.cmp_zero(bb, CmpPred::Gt, s);
                            self.branch_plain(bb, step_pos, pos_bb, neg_bb);
                            let lt = self.graph.compare(pos_bb, CmpPred::Lt, cur, stop);
                            let gt = self.graph.compare(neg_bb, CmpPred::Gt, cur, stop);
                            self.branch_plain(pos_bb, lt, body_pre, ex_tmp);
                            self.branch_plain(neg_bb, gt, body_pre, ex_tmp);
                            s
                        }
                    };
                    let mut ex_frame = frame.clone();
                    ex_frame.push_val(self.graph.const_i64(ex_tmp, 0));
                    self.emit_jump(ex_tmp, exhaust_pc, &ex_frame, &pins)?;
                    frame.stack[ipos] = StackSlot::RangeIter(
                        self.graph.binary(body_pre, BinaryOp::Add, cur, step_v),
                        stop,
                        step,
                    );
                    frame.push_val(cur);
                    self.emit_jump(body_pre, next_pc, &frame, &pins)?;
                    return Ok(());
                }
                Op::PopTop => {
                    frame.pop_slot("stack underflow")?;
                }
                Op::PopIter => {
                    for _ in 0..island::abi_layout().iter_stack_slots {
                        frame.pop_slot("POP_ITER underflow")?;
                    }
                }
                Op::PushNull => frame.stack.push(StackSlot::NULL),
                Op::Copy(d) => {
                    let idx = frame.stack_idx(d, "COPY OOB")?;
                    frame.stack.push(frame.stack[idx]);
                }
                Op::Swap(d) => {
                    let (idx, top) = (frame.stack_idx(d, "SWAP OOB")?, frame.stack.len() - 1);
                    frame.stack.swap(top, idx);
                }
                Op::Call(argc) => self.emit_call(&mut bb, argc, &mut frame)?,
                Op::BuildTuple(2) => {
                    let (b, a) = (frame.pop_val()?, frame.pop_val()?);
                    frame.stack.push(StackSlot::Tuple2(a, b));
                }
                Op::ReturnValue => {
                    let top = frame.pop_slot("RETURN_VALUE underflow")?;
                    if !frame.stack.is_empty() {
                        return Err(s_err("non-empty stack on return"));
                    }
                    let (rk, term) = if let StackSlot::Val(v) = top {
                        (RetKind::Scalar(self.val_ty(v)), Terminator::Return(v))
                    } else if let StackSlot::Tuple2(a, b) = top {
                        (
                            RetKind::Pair(self.val_ty(a), self.val_ty(b)),
                            Terminator::ReturnPair(a, b),
                        )
                    } else {
                        return Err(s_err("unsupported return shape"));
                    };
                    if self.ret_kind.replace(rk).is_some_and(|prev| prev != rk) {
                        return Err(s_err("inconsistent return shape"));
                    }
                    self.graph.set_term(bb, term);
                    return Ok(());
                }
                Op::BuildTuple(_) | Op::Unsupported(_) => {
                    return Err(LiftErr::Structural(format!("unsupported op {:?}", ins.op)));
                }
            }
            pc = next_pc;
        }
        Err(s_err("fell off end of bytecode"))
    }
}

type LiveStep = ([Option<usize>; 2], [Option<u16>; 2], [Option<u16>; 2]);

fn op_live(op: CanonicalOp, next: Option<usize>, off: &BTreeMap<u32, usize>) -> LiveStep {
    use CanonicalOp as Op;
    let tgt = |t| off.get(&t).copied();
    let (ns, nl, fall) = ([None; 2], [None; 2], [next, None]);
    match op {
        Op::ReturnValue | Op::Unsupported(_) | Op::BuildTuple(0 | 1 | 3..) => (ns, nl, nl),
        Op::Jump(t, _) => ([tgt(t), None], nl, nl),
        Op::PopJumpIf(t, _) | Op::PopJumpNone(t, _) | Op::ForIter(t) => ([next, tgt(t)], nl, nl),
        Op::StoreFast(a) => (fall, nl, [Some(a), None]),
        Op::StoreFastPair(a, b) => (fall, nl, [Some(a), Some(b)]),
        Op::StoreLoadFast(st, ld) => (fall, [Some(ld), None], [Some(st), None]),
        Op::LoadFast(a) => (fall, [Some(a), None], nl),
        Op::LoadFastPair(a, b) => (fall, [Some(a), Some(b)], nl),
        Op::Nop | Op::LoadConst(_) | Op::LoadSmallInt(_) | Op::LoadObject(_) => (fall, nl, nl),
        Op::LoadGlobal(..) | Op::LoadAttr(..) | Op::Call(_) | Op::BuildTuple(2) => (fall, nl, nl),
        Op::BinaryOp(_) | Op::UnaryNeg | Op::UnaryInvert | Op::UnaryNot => (fall, nl, nl),
        Op::CompareOp(_) | Op::ToBool | Op::GetIter | Op::PopIter | Op::PopTop => (fall, nl, nl),
        Op::PushNull | Op::Copy(_) | Op::Swap(_) => (fall, nl, nl),
    }
}

fn or_words(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d |= s;
    }
}

fn uniq_succs(succs: [Option<usize>; 2]) -> [Option<usize>; 2] {
    if succs[0] == succs[1] {
        [succs[0], None]
    } else {
        succs
    }
}

// Ref: V8 Maglev / TurboFan (v8/src/compiler/bytecode-analysis.cc) — single-pass backward liveness + LoopInfo assignments and dominance pinning
/// V8 Maglev/TurboFan-style single-pass backward bytecode liveness + `LoopInfo` analysis.
fn analyze_bytecode(
    insns: &[CanonicalInstr],
    offset_to_idx: &BTreeMap<u32, usize>,
    nlocals: usize,
) -> Result<BytecodeAnalysis, LiftErr> {
    let (words, n) = (nlocals.div_ceil(64), insns.len());
    let mut loops = BTreeMap::<usize, LoopInfo>::new();
    let mut fwd_preds = vec![0usize; n];
    fwd_preds[0] = 1;
    for (pc, ins) in insns.iter().enumerate() {
        let next = (pc + 1 < n).then_some(pc + 1);
        for s in uniq_succs(op_live(ins.op, next, offset_to_idx).0)
            .into_iter()
            .flatten()
        {
            if s <= pc {
                let lp = loops.entry(s).or_insert_with(|| LoopInfo {
                    end_pc: pc,
                    fwd_preds: 0,
                    assignments: vec![0u64; words],
                });
                lp.end_pc = lp.end_pc.max(pc);
            } else {
                fwd_preds[s] += 1;
            }
        }
    }
    let mut stack = Vec::<(usize, usize)>::new();
    let mut end_to_headers = BTreeMap::<usize, Vec<usize>>::new();
    for (&h, lp) in &mut loops {
        lp.fwd_preds = fwd_preds[h];
        while stack.last().is_some_and(|&(_, end)| end < h) {
            stack.pop();
        }
        if stack.last().is_some_and(|&(_, end)| lp.end_pc > end) {
            return Err(s_err("irreducible overlapping loop"));
        }
        stack.push((h, lp.end_pc));
        end_to_headers.entry(lp.end_pc).or_default().push(h);
    }
    for (pc, ins) in insns.iter().enumerate() {
        let next = (pc + 1 < n).then_some(pc + 1);
        for s in uniq_succs(op_live(ins.op, next, offset_to_idx).0)
            .into_iter()
            .flatten()
            .filter(|&s| s > pc)
        {
            if loops.range((pc + 1)..s).any(|(_, lp)| s <= lp.end_pc) {
                return Err(s_err("irreducible multi-entry loop"));
            }
        }
    }
    let mut live = vec![0u64; n * words];
    if words == 0 {
        return Ok(BytecodeAnalysis {
            live_in: live,
            live_words: 0,
            fwd_preds,
            loops,
        });
    }
    let (mut tmp, mut active) = (vec![0u64; words], Vec::<usize>::new());
    // Phase 1: single backward sweep computing forward live_in and LoopInfo.assignments.
    for pc in (0..n).rev() {
        if let Some(hs) = end_to_headers.get(&pc) {
            active.extend(hs);
        }
        tmp.fill(0);
        let next = (pc + 1 < n).then_some(pc + 1);
        let (succs, uses, defs) = op_live(insns[pc].op, next, offset_to_idx);
        for s in succs.into_iter().flatten().filter(|&s| s > pc) {
            or_words(&mut tmp, &live[s * words..(s + 1) * words]);
        }
        for (slots, on) in [(uses, true), (defs, false)] {
            let it = slots.into_iter().flatten().map(usize::from);
            for i in it.filter(|&i| i < nlocals) {
                let m = 1u64 << (i % 64);
                tmp[i / 64] = (tmp[i / 64] & !m) | (u64::from(on) * m);
            }
        }
        if let Some(&h) = active.last()
            && let Some(lp) = loops.get_mut(&h)
        {
            let it = defs.into_iter().flatten().map(usize::from);
            for i in it.filter(|&i| i < nlocals) {
                lp.assignments[i / 64] |= 1u64 << (i % 64);
            }
        }
        live[pc * words..(pc + 1) * words].copy_from_slice(&tmp);
        if active.last() == Some(&pc) {
            active.pop();
            if let Some(&parent) = active.last() {
                let child = loops[&pc].assignments.clone();
                or_words(
                    &mut loops.get_mut(&parent).expect("parent loop").assignments,
                    &child,
                );
            }
        }
    }
    // Phase 2: outermost-to-innermost single-pass loop-header propagation.
    for (&h, lp) in &loops {
        let hdr = live[h * words..(h + 1) * words].to_vec();
        if hdr.iter().all(|&w| w == 0) {
            continue;
        }
        for pc in (h + 1..=lp.end_pc).rev() {
            let next = (pc + 1 < n).then_some(pc + 1);
            let (succs, _, defs) = op_live(insns[pc].op, next, offset_to_idx);
            tmp.fill(0);
            let mut touched = false;
            for s in succs.into_iter().flatten() {
                let src = if s == h {
                    hdr.as_slice()
                } else if s > pc && s <= lp.end_pc {
                    &live[s * words..(s + 1) * words]
                } else {
                    continue;
                };
                or_words(&mut tmp, src);
                touched = true;
            }
            if !touched {
                continue;
            }
            let it = defs.into_iter().flatten().map(usize::from);
            for i in it.filter(|&i| i < nlocals) {
                tmp[i / 64] &= !(1u64 << (i % 64));
            }
            or_words(&mut live[pc * words..(pc + 1) * words], &tmp);
        }
    }
    Ok(BytecodeAnalysis {
        live_in: live,
        live_words: words,
        fwd_preds,
        loops,
    })
}

/// Fast structural pre-filter rejecting non-scalar code before patching `vectorcall`.
pub fn is_scalar_candidate(meta: &CodeMeta<'_>) -> bool {
    use CanonicalOp as Op;
    if !meta.is_plain_scalar_sig() {
        return false;
    }
    let mut prev_global = false;
    for item in meta.decode() {
        let Ok(ins) = item else { return false };
        if matches!(ins.op, Op::Unsupported(_) | Op::BuildTuple(0 | 1 | 3..))
            || (!prev_global && matches!(ins.op, Op::LoadAttr(..)))
        {
            return false;
        }
        if !matches!(ins.op, Op::Nop) {
            prev_global = matches!(ins.op, Op::LoadGlobal(..));
        }
    }
    true
}

/// Lift a plain Python function specialized for `arg_types` into a verified [`PrimGraph`].
pub fn lift_function<'py>(
    py: Python<'py>,
    info: &FnInfo<'py>,
    meta: &CodeMeta<'py>,
    arg_types: &[ValType],
    canon: &CanonicalBuiltins,
    watch_key: Option<WatchFn>,
) -> Result<LiftedFn, LiftErr> {
    if info.has_exception_table != 0 {
        return Err(LiftErr::UnsupportedExceptionTable);
    }
    let globals_dict = info
        .globals
        .as_ref()
        .map_or(std::ptr::null_mut(), pyo3::Bound::as_ptr);
    let builtins_dict = info
        .builtins
        .as_ref()
        .map_or(std::ptr::null_mut(), pyo3::Bound::as_ptr);
    if !meta.is_plain_scalar_sig() {
        return Err(s_err("unsupported signature or flags"));
    }
    if meta.argcount() != arg_types.len() {
        return Err(LiftErr::UnsupportedArgTypes("argcount mismatch".into()));
    }
    let (mut insns, mut offset_to_idx) = (Vec::new(), BTreeMap::new());
    for item in meta.decode() {
        let ins = item.map_err(s_err)?;
        offset_to_idx.insert(ins.offset, insns.len());
        insns.push(ins);
    }
    if insns.is_empty() {
        return Err(s_err("empty bytecode"));
    }
    let analysis = analyze_bytecode(&insns, &offset_to_idx, meta.nlocals())?;
    let mut graph = PrimGraph::new(arg_types.to_vec());
    let entry = graph.entry;
    let entry_frame = Frame {
        locals: (0..meta.nlocals())
            .map(|i| (i < arg_types.len()).then(|| graph.param(entry, i as u16)))
            .collect(),
        stack: Vec::new(),
    };
    let n_insns = insns.len();
    let mut ctx = LiftCtx {
        py,
        meta,
        insns,
        offset_to_idx,
        analysis,
        const_i64s: BTreeMap::new(),
        globals_dict,
        builtins_dict,
        canon,
        watch_key,
        graph,
        blocks_by_key: BTreeMap::new(),
        header_pins: BTreeMap::new(),
        states_per_pc: vec![0; n_insns],
        worklist: VecDeque::new(),
        watched_epochs: Vec::new(),
        ret_kind: None,
    };
    ctx.emit_jump(entry, 0, &entry_frame, &[])?;
    while let Some((pc, shape, bb)) = ctx.worklist.pop_front() {
        ctx.process_block(pc, &shape, bb)?;
    }
    let ret_kind = ctx.ret_kind.ok_or_else(|| s_err("no reachable return"))?;
    verify_graph(&ctx.graph).map_err(|e| LiftErr::Structural(format!("verify_graph: {e:?}")))?;
    let guards_in_loop = guards_in_loops(&ctx.graph);
    let has_safepoint = ctx
        .graph
        .insts
        .values()
        .any(|i| matches!(i.op, PrimOp::SafepointPoll {}));
    Ok(LiftedFn {
        graph: ctx.graph,
        ret_kind,
        epoch_checks: ctx.watched_epochs,
        guards_in_loop,
        has_safepoint,
    })
}
