// SPDX-License-Identifier: MIT
//! Dual-ISA (`x86_64` / `aarch64`) multi-block CFG compiler stratified behind [`TargetIsa`].

#![forbid(unsafe_code)]

mod a64;
mod isa;
mod ra;
mod x86;

use std::mem::offset_of;

use v16_ir::{Math1, PrimGraph, py_floordiv_f64, py_mod_f64, verify_graph};

pub use a64::AArch64;
pub use isa::{CodegenError, CompiledArtifact, TargetArch, TargetIsa};
pub use x86::X86_64;

pub const STATUS_OK: i32 = 0;
pub const STATUS_DEOPT: i32 = 1;
pub const STATUS_SAFEPOINT: i32 = 2;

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
    pub hypot: extern "C" fn(f64, f64) -> f64,
    pub floor_div_f64: extern "C" fn(f64, f64) -> f64,
    pub mod_f64: extern "C" fn(f64, f64) -> f64,
}

extern "C" fn rt_sqrt(x: f64) -> f64 { x.sqrt() }
extern "C" fn rt_sin(x: f64) -> f64 { x.sin() }
extern "C" fn rt_cos(x: f64) -> f64 { x.cos() }
extern "C" fn rt_fabs(x: f64) -> f64 { x.abs() }
extern "C" fn rt_floor(x: f64) -> f64 { x.floor() }
extern "C" fn rt_ceil(x: f64) -> f64 { x.ceil() }
extern "C" fn rt_hypot(x: f64, y: f64) -> f64 { x.hypot(y) }
extern "C" fn rt_floor_div_f64(x: f64, y: f64) -> f64 { py_floordiv_f64(x, y) }
extern "C" fn rt_mod_f64(x: f64, y: f64) -> f64 { py_mod_f64(x, y) }

impl Default for LibmTable {
    fn default() -> Self {
        Self {
            sqrt: rt_sqrt,
            sin: rt_sin,
            cos: rt_cos,
            fabs: rt_fabs,
            floor: rt_floor,
            ceil: rt_ceil,
            hypot: rt_hypot,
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
    }
}

pub(crate) const LIBM_HYPOT_OFF: i32 = offset_of!(LibmTable, hypot) as i32;
pub(crate) const LIBM_FLOORDIV_OFF: i32 = offset_of!(LibmTable, floor_div_f64) as i32;
pub(crate) const LIBM_MOD_OFF: i32 = offset_of!(LibmTable, mod_f64) as i32;

fn compile_with<I: TargetIsa>(graph: &PrimGraph) -> Result<CompiledArtifact, CodegenError> {
    verify_graph(graph).map_err(|e| CodegenError(format!("verify_graph failed: {e:?}")))?;
    let (func, out) = ra::allocate_and_verify::<I>(graph)?;
    let (bytes, cfi) = I::emit_function(&func, &out)?;
    CompiledArtifact::seal::<I>(bytes, cfi)
}

/// Compile and decode-verify a multi-block [`PrimGraph`] for `arch`.
pub fn compile_graph(graph: &PrimGraph, arch: TargetArch) -> Result<CompiledArtifact, CodegenError> {
    match arch {
        TargetArch::X86_64 => compile_with::<X86_64>(graph),
        TargetArch::AArch64 => compile_with::<AArch64>(graph),
    }
}
