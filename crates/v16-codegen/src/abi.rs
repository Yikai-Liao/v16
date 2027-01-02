// SPDX-License-Identifier: MIT
//! Typed C-ABI runtime waist and `offset_of!` accessors shared by codegen backends.

use std::mem::offset_of;

use v16_ir::{BinaryOp, Math1, Math2, py_floordiv_f64, py_mod_f64, py_pow_f64};

pub const STATUS_OK: i32 = 0;
pub const STATUS_DEOPT: i32 = 1;
pub const STATUS_SAFEPOINT: i32 = 2;

/// IEEE-754 bit patterns of `-2^63` and `+2^63` bounding exact `f64 -> i64` truncation.
pub(crate) const F64_I64_MIN_BITS: u64 = 0xC3E0_0000_0000_0000;
pub(crate) const F64_I64_MAX_BITS: u64 = 0x43E0_0000_0000_0000;

/// 16-byte integer pair returned in `(RAX, RDX)` on x86_64 SysV and `(x0, x1)` on AAPCS64.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MathStatus {
    pub bits: u64,
    pub ok: u64,
}

/// Runtime helper function table passed through [`JitRuntime`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibmTable {
    pub math1: [extern "C" fn(f64) -> f64; Math1::COUNT],
    pub math2: [extern "C" fn(f64, f64) -> f64; 3],
    pub pow_f64: extern "C" fn(f64, f64) -> MathStatus,
    pub floor_div_f64: extern "C" fn(f64, f64) -> f64,
    pub mod_f64: extern "C" fn(f64, f64) -> f64,
}

macro_rules! math1_fns {
    ($($fn_name:ident => $var:ident),+ $(,)?) => {
        $(extern "C" fn $fn_name(x: f64) -> f64 { Math1::$var.eval_raw(x) })+
        const MATH1_TABLE: [extern "C" fn(f64) -> f64; Math1::COUNT] = [$($fn_name),+];
    };
}

math1_fns!(
    rt_sqrt => Sqrt, rt_cbrt => Cbrt, rt_sin => Sin, rt_cos => Cos, rt_tan => Tan,
    rt_asin => Asin, rt_acos => Acos, rt_atan => Atan, rt_sinh => Sinh, rt_cosh => Cosh,
    rt_tanh => Tanh, rt_asinh => Asinh, rt_acosh => Acosh, rt_atanh => Atanh, rt_exp => Exp,
    rt_exp2 => Exp2, rt_expm1 => Expm1, rt_log => Log, rt_log2 => Log2, rt_log10 => Log10,
    rt_log1p => Log1p, rt_fabs => Fabs, rt_floor => Floor, rt_ceil => Ceil, rt_trunc => Trunc,
    rt_degrees => Degrees, rt_radians => Radians,
);

extern "C" fn rt_hypot(x: f64, y: f64) -> f64 {
    if crate::TargetArch::host_is_aarch64() {
        v16_ir::stdlib_math::py_hypot_f64(x, y)
    } else {
        v16_ir::stdlib_math::py_hypot_f64_dekker(x, y)
    }
}
extern "C" fn rt_atan2(x: f64, y: f64) -> f64 {
    x.atan2(y)
}
extern "C" fn rt_copysign(x: f64, y: f64) -> f64 {
    x.copysign(y)
}
extern "C" fn rt_pow_f64(x: f64, y: f64) -> MathStatus {
    match py_pow_f64(x, y) {
        Some(r) => MathStatus {
            bits: r.to_bits(),
            ok: 1,
        },
        None => MathStatus { bits: 0, ok: 0 },
    }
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
            math1: MATH1_TABLE,
            math2: [rt_hypot, rt_atan2, rt_copysign],
            pow_f64: rt_pow_f64,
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
    pub guard_ptr: *const usize,
    pub guard_expected: usize,
}

pub(crate) const RT_EVAL_BREAKER_PTR_OFF: i32 = offset_of!(JitRuntime, eval_breaker_ptr) as i32;
pub(crate) const RT_CLEAN_EVAL_BREAKER_OFF: i32 = offset_of!(JitRuntime, clean_eval_breaker) as i32;
pub(crate) const RT_LIBM_TABLE_OFF: i32 = offset_of!(JitRuntime, libm_table) as i32;
pub(crate) const RT_GUARD_PTR_OFF: i32 = offset_of!(JitRuntime, guard_ptr) as i32;
pub(crate) const RT_GUARD_EXPECTED_OFF: i32 = offset_of!(JitRuntime, guard_expected) as i32;

pub(crate) const fn libm1_offset(func: Math1) -> i32 {
    const {
        assert!(size_of::<extern "C" fn(f64) -> f64>() == 8);
    }
    offset_of!(LibmTable, math1) as i32 + (func as i32) * 8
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
    /// Checked `math.pow` returning `MathStatus` (`bits`, `ok`) in integer pair registers.
    Pow(i32),
}

pub(crate) const fn classify_f64_bin(op: BinaryOp) -> Option<F64Bin> {
    let m2 = offset_of!(LibmTable, math2) as i32;
    match op {
        BinaryOp::Add => Some(F64Bin::Alu(F64Alu::Add)),
        BinaryOp::Sub => Some(F64Bin::Alu(F64Alu::Sub)),
        BinaryOp::Mul => Some(F64Bin::Alu(F64Alu::Mul)),
        BinaryOp::Div => Some(F64Bin::Alu(F64Alu::Div)),
        BinaryOp::Math(m @ (Math2::Hypot | Math2::Atan2 | Math2::Copysign)) => {
            Some(F64Bin::Libm(m2 + (m as i32) * 8, false))
        }
        BinaryOp::Math(Math2::Pow) => Some(F64Bin::Pow(offset_of!(LibmTable, pow_f64) as i32)),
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
