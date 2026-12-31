# Backend Codegen, RegAlloc, ISel, OSR & CodePool

## 1. Baseline V16 Status & Remaining Gaps (`79881de`)

| Component | Current Code | Status & Remaining Gap |
|---|---|---|
| Register pools & emitter | `crates/v16-codegen/src/{ra,x86,a64}.rs` | **Landed in `W1-B`**: direct-reg dual-ISA emission, expanded `MachineEnv`, `cset`, `Compare+BranchIf` fusion, and O(N) RPO fallthrough layout. |
| RegAlloc latency & security | `crates/v16-codegen/src/ra.rs` | **`W1-B` landed**: whole-fn `debug_labels` removed and release `< 2^24` spill-slot guard (`GHSA-grwg-pjfq-cww7` / `RUSTSEC-2026-0634`) active. **Open (`S15`)**: single-tier `Ion` only (no `Fastalloc` Tier-1 yet). |
| Instruction selection | `crates/v16-codegen/src/{x86,a64}.rs` | Hand-coded 1-to-1 per-`PrimOp` macro-expansion; fine for 7 scalar ops, insufficient once `Obj`/field/subscr/memory addressing modes (`lea`, `[base+idx*8+disp]`, `madd`/`fmadd`, `cbz`/`tbz`) land. |
| OSR & Deopt tables | `crates/v16-codegen/src/isa.rs`, `crates/v16-py/src/dispatch.rs` | No PC-indexed `StackMap`/deopt table (`S8`) and no loop OSR (`S13`, single-call long loops never tier up). |
| W^X CodePool & `.eh_frame` | `crates/v16-codepool/src/{os_wx,eh_frame,sym_table}.rs` | **Landed in `S2a` (`79881de`, PR #147)**: `O(log N)` half-open `[start_pc, end_pc)` `SymTable::lookup_pc` predecessor lookup + overlap rejection (plus W^X `memfd_create + F_SEAL_WRITE` & `gimli 0.34`). **Open**: live `SymSpec` registration (`S2c`) and multi-unit slab + bulk `__register_frame` (`W3-b`). |
| Scalar-only codegen | `crates/v16-codegen/src/ra.rs` | `RegClass::Vector` hits `unreachable!()`; no loop unrolling or NEON/SSE2/AVX2 paths yet (correctly deferred until buffer/list IR & bounds-check hoisting exist). |

## 2. Verified 2024–2026 SOTA Targets & Red-Team Corrections

1. **Dual-Tier `regalloc2` (`Fastalloc` Tier-1 + `Ion` Tier-2 + `Checker`) + `GHSA-grwg-pjfq-cww7` Guard**:
   - `regalloc2 0.15.x` ships `Algorithm::Fastalloc` (~6× faster single-pass backward RA) behind the same `Function` trait. Use `Fastalloc` for cold/huge functions, `Ion` for hot loops (since `Fastalloc` assigns stack spillslots to cross-block live-ins and used block params at block boundaries in `src/fastalloc/mod.rs:1344–1405`), `Checker` in tests, and always fail closed when `out.num_spillslots >= (1 << 24)`.
   - **`Fastalloc` red-team pitfalls (`regalloc2 0.15.4` source audit)**:
     1. **Never use `Output::debug_locations` for `S8` Deopt `StackMap`s**: `src/fastalloc/mod.rs` (`429`, `1113–1115`, `1544–1554`) stores only one `(ProgPoint, ProgPoint, Allocation)` tuple per `VReg` (`vreg_to_live_inst_range`), cannot represent multi-segment register/stack transitions across a `VReg`'s lifetime, omits labels outside `[point_start, point_end]` in `build_debug_info()`, and is outside `Checker`'s allocation/move verification scope. Always pass live deopt values as explicit `Operand::any_use` operands on `Guard`/`Deopt` instructions and read `Checker`-verified `Output::inst_allocs`.
     2. **Initial LRU ordering allocates callee-saved registers before caller-saved ones**: `src/fastalloc/mod.rs` (`442–450`, `709`) unions `preferred_regs_by_class` and `non_preferred_regs_by_class` into one hardware-ordered `PRegSet` and selects registers via `Lru::last`; in `src/fastalloc/lru.rs`'s initial `Lru::new` ring (`34–59`, `108–129`, before `poke` reorders usage), `Lru::last` walks backward from `data[head].prev` (highest hardware encoding first—so when a 0-spill call-free `x86_64` function allocates both `RT_REG_HW = 15` (`R15`) and `14` (`R14`) from `crates/v16-codegen/src/x86.rs`'s `MachineEnv`, `used_callee_saves` at `x86.rs:657` raises `cs_bytes` from `0` to `16` with `frame_sub = ((cs_bytes + 24 + out.num_spillslots * 8 + 15) & !15) - cs_bytes = 32` at `num_spillslots = 0`, growing `PrologueCfi::frame_size = 8 + cs_bytes + frame_sub` from `40` to `56`). Strip `non_preferred_regs_by_class` on call-free (`!func.needs_rt`) `Fastalloc` runs (retrying with full `MachineEnv` if needed).
     3. **Handle `RegAllocError::TooManyLiveRegs` via `Ion` fallback**: `src/fastalloc/mod.rs` (`196`, `574–597`, `707–714`) returns `Err(RegAllocError::TooManyLiveRegs)` when single-pass fixed-reg or scratch allocation runs out of available registers; in `S15`, catch `TooManyLiveRegs` in `crates/v16-codegen/src/ra.rs` and fall back to `Algorithm::Ion`.
   - Keep **TPDE** (TUM, `arXiv:2505.22610`, May 2025: Wei 2007 + Kohn 2018 $O(N)$ loop-forest liveness + fused single-pass ISel/RA/encode, 8–24× faster than LLVM `-O0`) or V8 Maglev's `StraightForwardRegisterAllocator` as Tier-0 blueprint *only* if `Fastalloc` still misses latency budgets on huge cold functions.
   - Reject Copy-and-Patch / Deegen (PLDI 2025) for optimizing tier (forfeits cross-stencil global regalloc/ISel).
2. **OSR with Exact Invalidation Semantics (Red-Team Fix)**:
   - Follow V8 Maglev's OSR-via-deopt-through-interpreter model, **with V8 `dc8880d4cbe0` (Bug `416431775`) correction**: **DO invalidate OSR code on in-loop deopts** (only skip invalidation for outside-loop exits — skipping in-loop causes deopt-reentry thrashing!). Fuzz `deopt_frame_distance`.
3. **Standalone `cranelift-isle` ISel (Wave 3+)**:
   - Verified completely decoupled (`islec` + `Context` trait, zero `cranelift-codegen` dep). Adopt once object/field/container memory ops land so addressing modes (`lea`, `madd`/`fmadd`, `cbz`/`tbz`) pay off.
4. **Sealed W^X Slab + Bulk `.eh_frame` + `libgcc`/`libunwind` Parity**:
   - Batch functions into sealed W^X slabs and bulk-register `.eh_frame` (`SymTable::lookup_pc` already uses `BTreeMap` predecessor lookup as of `S2a` / `79881de`).
   - **Red-team unwind trap**: `libgcc` replaced its global mutex with an optimistic B-tree, and glibc `_dl_find_object` only tracks loaded ELF objects (not raw JIT slabs). Crucially, `libgcc` `__register_frame` (CIE buffer) differs from LLVM `libunwind` (single FDE / `__unw_add_dynamic_fde`) — test bulk registration on **both Linux (`libgcc`) and macOS (`libunwind`)**! Watch Linux **SFrame V3** strictly as additive `perf`/eBPF profiling metadata, not DWARF replacement.

## 3. Open-Source References (`// Ref:`)

- `bytecodealliance/regalloc2`: `src/fastalloc/{mod,lru}.rs`, `src/ion/`, `src/checker.rs` (`GHSA-grwg-pjfq-cww7` / `RUSTSEC-2026-0634`)
- `bytecodealliance/wasmtime`: `cranelift/isle/`, `cranelift/codegen/src/isa/{x64,aarch64}/lower.isle`, `MachBuffer::user_stack_maps` (`UserStackMap`)
- `tpde2/tpde`: `tpde/` (Schwarz/Kamm/Engelke, May 2025, `arXiv:2505.22610`; Kohn 2018 + Wei 2007)
- `v8/v8`: `src/maglev/maglev-code-generator.cc`, `src/codegen/safepoint-table.h`, commit `dc8880d4cbe0`
- `ruby/ruby`: `zjit/src/backend/{x86_64,arm64}/`, `zjit/src/state.rs`

## 4. Concrete TODO Slices

- [x] **W1-B (Landed on `main`)**: Land direct-reg dual-ISA emission, expanded `MachineEnv` (AArch64 `x4..14, x19..28, d8..15` w/ AADWARF64 `72..=79`; x86 `RAX/RCX/RDX`), `Operand::reg_def_at_start`, `cset`, `Compare+BranchIf` fusion, O(N) RPO fallthrough layout, pinned `rt`, dual-ISA native ARM64 execution tests + poison canary, drop whole-fn `debug_labels`, and `< 2^24` spill-slot guard.
- [x] **S2a (Landed at `79881de`, PR #147)**: `O(log N)` half-open `[start_pc, end_pc)` `SymTable` lookup & overlap rejection.
- [ ] **S6b / S7 / S8 / S13 / S15**: Land backend domain-guard hoisting (`S6b`), register-pair `JitOutcome` ABI (`S7`), `Output::inst_allocs`-backed `FrameState` stack maps (`S8`), stock-wheel PEP 669 local `JUMP` `while`/`FOR_ITER` Loop OSR (`S13`), and `Fastalloc` Tier-1 gate (`S15`) per [`closed-loop-architecture.md`](../closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan).
- [ ] **W3-b (Post-`S15`)**: Sealed multi-unit W^X arena/slab allocator + dual `libgcc`/`libunwind` bulk `.eh_frame` registration.
- [ ] **W3-c (Post-`S15`)**: Adopt standalone `cranelift-isle` for addressing-mode ISel (`x64`/`aarch64` `.isle`), followed by loop unrolling & `RegClass::Vector` NEON/SSE2/AVX2 once buffer/list IR + bounds-check hoisting exist.
