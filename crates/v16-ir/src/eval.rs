// SPDX-License-Identifier: MIT
//! Python-exact reference interpreter over a verified multi-block [`PrimGraph`].

use cranelift_entity::EntityRef;

use crate::algebra::{eval_binary, eval_cast, eval_unary};
use crate::graph::{PrimGraph, Terminator};
use crate::op::PrimOp;
use crate::rep::{BlockId, Val, ValueId};

/// Value returned by [`eval_reference`] for single- or tuple-returning graphs.
#[derive(Debug, Clone)]
pub enum EvalVal {
    Single(Val),
    Tuple(Box<[Val]>),
}

impl EvalVal {
    /// Unwrap a single scalar return value (panics if the graph returned a tuple).
    pub fn unwrap_single(self) -> Val {
        match self {
            Self::Single(v) => v,
            Self::Tuple(_) => panic!("expected EvalVal::Single, got Tuple"),
        }
    }
}

/// Non-value exit returned by [`eval_reference`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalExit {
    Deopt(u32),
    Safepoint,
    StepLimit,
}

/// Evaluate a verified multi-block [`PrimGraph`] against exact Python scalar semantics.
pub fn eval_reference(
    graph: &PrimGraph,
    args: &[Val],
    step_limit: usize,
) -> Result<EvalVal, EvalExit> {
    eval_reference_checked(graph, args, step_limit, || false)
}

/// Evaluate a verified [`PrimGraph`], exiting with [`EvalExit::Safepoint`] when `poll_trip` fires.
pub fn eval_reference_checked(
    graph: &PrimGraph,
    args: &[Val],
    step_limit: usize,
    mut poll_trip: impl FnMut() -> bool,
) -> Result<EvalVal, EvalExit> {
    assert_eq!(args.len(), graph.param_types.len(), "arg count mismatch");
    let mut vals = vec![None::<Val>; graph.value_types.len()];
    let (mut cur, mut steps) = (graph.entry, 0usize);
    let get = |vals: &[Option<Val>], v: ValueId| vals[v.index()].expect("defined value");
    let mut tick = || {
        if steps >= step_limit {
            return Err(EvalExit::StepLimit);
        }
        steps += 1;
        Ok(())
    };

    loop {
        let blk = &graph.blocks[cur];
        for &iid in &blk.insts {
            tick()?;
            let inst = &graph.insts[iid];
            let res = match inst.op {
                PrimOp::Param { index } => Some(args[usize::from(index)]),
                PrimOp::Constant { val } => Some(val.to_val()),
                PrimOp::Unary { op, val } => {
                    Some(eval_unary(op, get(&vals, val)).ok_or(EvalExit::Deopt(1))?)
                }
                PrimOp::Binary { op, lhs, rhs } => Some(
                    eval_binary(op, get(&vals, lhs), get(&vals, rhs)).ok_or(EvalExit::Deopt(1))?,
                ),
                PrimOp::Compare { pred, lhs, rhs } => {
                    Some(Val::Bool(match (get(&vals, lhs), get(&vals, rhs)) {
                        (Val::I64(a), Val::I64(b)) => pred.eval_i64(a, b),
                        (Val::F64(a), Val::F64(b)) => pred.eval_f64(a, b),
                        _ => unreachable!("unverified compare operand types"),
                    }))
                }
                PrimOp::Cast { to, val } => {
                    Some(eval_cast(get(&vals, val), to).ok_or(EvalExit::Deopt(1))?)
                }
                PrimOp::Guard {
                    cond,
                    invert,
                    reason,
                } => {
                    let ok = matches!(get(&vals, cond), Val::Bool(true));
                    if ok == invert {
                        return Err(EvalExit::Deopt(reason));
                    }
                    None
                }
                PrimOp::SafepointPoll {} => {
                    if poll_trip() {
                        return Err(EvalExit::Safepoint);
                    }
                    None
                }
            };
            if let (Some((v, _)), Some(r)) = (inst.result, res) {
                vals[v.index()] = Some(r);
            }
        }
        tick()?;
        let (next, out_args): (BlockId, &[ValueId]) = match &blk.term {
            Terminator::Jump { target, args } => (*target, args),
            Terminator::BranchIf {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                if matches!(vals[cond.index()], Some(Val::Bool(true))) {
                    (*then_bb, then_args)
                } else {
                    (*else_bb, else_args)
                }
            }
            Terminator::Return(v) => return Ok(EvalVal::Single(get(&vals, *v))),
            Terminator::ReturnTuple(vs) => {
                return Ok(EvalVal::Tuple(vs.iter().map(|&v| get(&vals, v)).collect()));
            }
            Terminator::Deopt { reason } => return Err(EvalExit::Deopt(*reason)),
        };
        let snap: Vec<Val> = out_args.iter().map(|&a| get(&vals, a)).collect();
        for (&(p, _), val) in graph.blocks[next].params.iter().zip(snap) {
            vals[p.index()] = Some(val);
        }
        cur = next;
    }
}
