// SPDX-License-Identifier: MIT
//! Dual-ISA (`x86_64` / `aarch64`) multi-block CFG compiler stratified behind [`TargetIsa`].

#![forbid(unsafe_code)]

#[cfg(not(target_pointer_width = "64"))]
compile_error!("V16 requires a 64-bit target");

mod a64;
mod abi;
mod isa;
mod ra;
mod x86;

use std::borrow::Cow;

use v16_ir::{PrimGraph, lower_domain_guards, verify_graph};

pub use a64::AArch64;
pub use abi::{JitRuntime, LibmTable, MathStatus, STATUS_DEOPT, STATUS_OK, STATUS_SAFEPOINT};
pub use isa::{CodegenError, CompiledArtifact, TargetArch, TargetIsa};
pub use x86::X86_64;

fn compile_with<I: TargetIsa>(graph: &PrimGraph) -> Result<CompiledArtifact, CodegenError> {
    verify_graph(graph).map_err(|e| CodegenError(format!("verify_graph failed: {e:?}")))?;
    let lowered = if graph.domain_guards_lowered() {
        Cow::Borrowed(graph)
    } else {
        let mut g = graph.clone();
        lower_domain_guards(&mut g);
        Cow::Owned(g)
    };
    let (func, out) = ra::allocate_and_verify::<I>(&lowered)?;
    let (bytes, cfi, pc_spans) = I::emit_function(&func, &out)?;
    Ok(CompiledArtifact::seal::<I>(bytes, cfi)?
        .with_telemetry(ra::count_spilled_vregs(&out), pc_spans))
}

/// Compile and decode-verify a multi-block [`PrimGraph`] for `arch`.
pub fn compile_graph(
    graph: &PrimGraph,
    arch: TargetArch,
) -> Result<CompiledArtifact, CodegenError> {
    match arch {
        TargetArch::X86_64 => compile_with::<X86_64>(graph),
        TargetArch::AArch64 => compile_with::<AArch64>(graph),
    }
}
