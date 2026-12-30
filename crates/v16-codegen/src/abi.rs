// SPDX-License-Identifier: MIT
//! Typed C-ABI runtime waist and `offset_of!` accessors shared by codegen backends.

use std::mem::offset_of;

use v16_ir::{BinaryOp, Math1, Math2, py_floordiv_f64, py_mod_f64};

pub const STATUS_OK: i32 = 0;
pub const STATUS_DEOPT: i32 = 1;
pub const STATUS_SAFEPOINT: i32 = 2;

/// IEEE-754 bit patterns of `-2^63` and `+2^63` bounding exact `f64 -> i64` truncation.
pub(crate) const F64_I64_MIN_BITS: u64 = 0xC3E0_0000_0000_0000;
pub(crate) const F64_I64_MAX_BITS: u64 = 0x43E0_0000_0000_0000;
/// Largest `f64` whose `exp()` is finite (`709.78271289338397_f64`); larger finite inputs deopt.
pub(crate) const F64_EXP_MAX_BITS: u64 = 0x4086_2E42_FEFA_39EF;

/// Runtime helper function table passed through [`JitRuntime`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibmTable {
    pub sqrt: extern "C" fn(f64) -> f64,
    pub sin: extern "C" fn(f64) -> f64,
    pub cos: extern "C" fn(f64) -> f64,
    pub fabs: extern "C" fn(f64) -> f64,
    pub floor: extern "C" fn(f64) -> f64,
    pub ceil: extern "C" fn(f64) -> f64,
    pub exp: extern "C" fn(f64) -> f64,
    pub hypot: extern "C" fn(f64, f64) -> f64,
    pub copysign: extern "C" fn(f64, f64) -> f64,
    pub floor_div_f64: extern "C" fn(f64, f64) -> f64,
    pub mod_f64: extern "C" fn(f64, f64) -> f64,
}

extern "C" fn rt_sqrt(x: f64) -> f64 {
    x.sqrt()
}
extern "C" fn rt_sin(x: f64) -> f64 {
    x.sin()
}
extern "C" fn rt_cos(x: f64) -> f64 {
    x.cos()
}
extern "C" fn rt_fabs(x: f64) -> f64 {
    x.abs()
}
extern "C" fn rt_floor(x: f64) -> f64 {
    x.floor()
}
extern "C" fn rt_ceil(x: f64) -> f64 {
    x.ceil()
}
extern "C" fn rt_exp(x: f64) -> f64 {
    x.exp()
}
extern "C" fn rt_hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}
extern "C" fn rt_copysign(x: f64, y: f64) -> f64 {
    x.copysign(y)
}
extern "C" fn rt_floor_div_f64(x: f64, y: f64) -> f64 {
    py_floordiv_f64(x, y)
}
extern "C" fn rt_mod_f64(x: f64, y: f64) -> f64 {
    py_mod_f64(x, y)
}

impl Default for LibmTable {
    fn default() -> Self {
        Self {
            sqrt: rt_sqrt,
            sin: rt_sin,
            cos: rt_cos,
            fabs: rt_fabs,
            floor: rt_floor,
            ceil: rt_ceil,
            exp: rt_exp,
            hypot: rt_hypot,
            copysign: rt_copysign,
            floor_div_f64: rt_floor_div_f64,
            mod_f64: rt_mod_f64,
        }
    }
}

/// Per-invocation runtime context for JIT code:
/// `extern "C" fn(args: *const u64, rt: *const JitRuntime, out_bits: *mut u64) -> i32`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct JitRuntime {
    pub eval_breaker_ptr: *const usize,
    pub clean_eval_breaker: usize,
    pub libm_table: *const LibmTable,
}

pub(crate) const RT_EVAL_BREAKER_PTR_OFF: i32 = offset_of!(JitRuntime, eval_breaker_ptr) as i32;
pub(crate) const RT_CLEAN_EVAL_BREAKER_OFF: i32 = offset_of!(JitRuntime, clean_eval_breaker) as i32;
pub(crate) const RT_LIBM_TABLE_OFF: i32 = offset_of!(JitRuntime, libm_table) as i32;

pub(crate) const fn libm1_offset(func: Math1) -> i32 {
    match func {
        Math1::Sqrt => offset_of!(LibmTable, sqrt) as i32,
        Math1::Sin => offset_of!(LibmTable, sin) as i32,
        Math1::Cos => offset_of!(LibmTable, cos) as i32,
        Math1::Fabs => offset_of!(LibmTable, fabs) as i32,
        Math1::Floor => offset_of!(LibmTable, floor) as i32,
        Math1::Ceil => offset_of!(LibmTable, ceil) as i32,
        Math1::Exp => offset_of!(LibmTable, exp) as i32,
    }
}

/// Inline hardware `f64` ALU operations.
pub(crate) enum F64Alu {
    Add,
    Sub,
    Mul,
    Div,
}

/// Single-authority classification for `f64` binary ops shared by `TargetIsa` and backends.
pub(crate) enum F64Bin {
    Alu(F64Alu),
    /// `(LibmTable byte offset, requires non-zero rhs guard)`.
    Libm(i32, bool),
}

pub(crate) const fn classify_f64_bin(op: BinaryOp) -> Option<F64Bin> {
    match op {
        BinaryOp::Add => Some(F64Bin::Alu(F64Alu::Add)),
        BinaryOp::Sub => Some(F64Bin::Alu(F64Alu::Sub)),
        BinaryOp::Mul => Some(F64Bin::Alu(F64Alu::Mul)),
        BinaryOp::Div => Some(F64Bin::Alu(F64Alu::Div)),
        BinaryOp::Math(Math2::Hypot) => {
            Some(F64Bin::Libm(offset_of!(LibmTable, hypot) as i32, false))
        }
        BinaryOp::Math(Math2::Copysign) => {
            Some(F64Bin::Libm(offset_of!(LibmTable, copysign) as i32, false))
        }
        BinaryOp::FloorDiv => Some(F64Bin::Libm(
            offset_of!(LibmTable, floor_div_f64) as i32,
            true,
        )),
        BinaryOp::Mod => Some(F64Bin::Libm(offset_of!(LibmTable, mod_f64) as i32, true)),
        BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl | BinaryOp::Shr => {
            None
        }
    }
}
