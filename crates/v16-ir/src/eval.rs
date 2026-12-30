// SPDX-License-Identifier: MIT
//! Python-exact reference interpreter over a verified multi-block [`PrimGraph`].

use cranelift_entity::EntityRef;

use crate::algebra::{eval_binary, eval_cast, eval_unary};
use crate::graph::{PrimGraph, Terminator};
use crate::op::PrimOp;
use crate::rep::{BlockId, Val, ValueId};

/// Value returned by [`eval_reference`] for single- or pair-returning graphs.
#[derive(Debug, Clone, Copy)]
pub enum EvalVal {
    Single(Val),
    Pair(Val, Val),
}

impl EvalVal {
    /// Unwrap a single scalar return value (panics if the graph returned a pair).
    pub fn unwrap_single(self) -> Val {
        match self {
            Self::Single(v) => v,
            Self::Pair(..) => panic!("expected EvalVal::Single, got Pair"),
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

    loop {
        let blk = &graph.blocks[cur];
        for &iid in &blk.insts {
            if steps >= step_limit {
                return Err(EvalExit::StepLimit);
            }
            steps += 1;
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
        if steps >= step_limit {
            return Err(EvalExit::StepLimit);
        }
        steps += 1;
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
            Terminator::ReturnPair(a, b) => {
                return Ok(EvalVal::Pair(get(&vals, *a), get(&vals, *b)));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::{BinaryOp, CmpPred};
    use crate::rep::ValType;

    #[test]
    fn return_pair_and_safepoint_exit() {
        let mut g = PrimGraph::new(vec![ValType::I64, ValType::F64]);
        let e = g.entry;
        let a = g.param(e, 0);
        let b = g.param(e, 1);
        g.set_term(e, Terminator::ReturnPair(b, a));
        match eval_reference(&g, &[Val::I64(7), Val::F64(-0.0)], 32).expect("pair eval") {
            EvalVal::Pair(x, y) => {
                assert!(x.bit_eq(Val::F64(-0.0)));
                assert!(y.bit_eq(Val::I64(7)));
            }
            EvalVal::Single(_) => panic!("expected pair"),
        }

        let mut lp = PrimGraph::new_i64(1);
        let le = lp.entry;
        let n = lp.param(le, 0);
        let z = lp.const_i64(le, 0);
        let one = lp.const_i64(le, 1);
        let hdr = lp.add_block();
        let body = lp.add_block();
        let exit = lp.add_block();
        let i = lp.add_block_param(hdr, ValType::I64);
        lp.set_term(
            le,
            Terminator::Jump {
                target: hdr,
                args: vec![z],
            },
        );
        let cond = lp.compare(hdr, CmpPred::Lt, i, n);
        lp.set_term(
            hdr,
            Terminator::BranchIf {
                cond,
                then_bb: body,
                then_args: vec![],
                else_bb: exit,
                else_args: vec![],
            },
        );
        let _ = lp.safepoint(body);
        let ni = lp.binary(body, BinaryOp::Add, i, one);
        lp.set_term(
            body,
            Terminator::Jump {
                target: hdr,
                args: vec![ni],
            },
        );
        lp.set_term(exit, Terminator::Return(i));

        let mut polls = 0usize;
        let res = eval_reference_checked(&lp, &[Val::I64(10)], 200, || {
            polls += 1;
            polls == 3
        });
        assert_eq!(res.unwrap_err(), EvalExit::Safepoint);
        assert_eq!(polls, 3);
    }
}
