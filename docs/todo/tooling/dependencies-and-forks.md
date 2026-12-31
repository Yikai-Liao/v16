# Dependencies, Standalone Crate Verdicts & `asmkit` Fork Plan

> Enforces [`AGENTS.md`](../../../AGENTS.md) Architectural Sovereignty: **NO LLVM family, NO monolithic JIT lock-in**; reuse sharp, decoupled sub-JIT crates while owning Python-first IR, W^X-safe data-table ICs, SROA, RC, and deopt.

## 1. Standalone Rust Crate Selection Table (Red-Team Verified)

| Crate | Current Status | License | Verdict | Exact Role & Rationale |
|---|---|---|---|---|
| **`Yikai-Liao/stria`** | In `Cargo.toml` | BSD-2-Clause | **Deepen reuse (Core)** | `#![forbid(unsafe_code)]`; `FlatMap` for cold registries & GVN; `EpochCache` (2-way bounded O(1)-reset) for Rust-side TLS caches; 0 new deps. |
| **`cranelift-entity` `0.139`** | In `Cargo.toml` | Apache-2.0 w/ LLVM-exc | **Deepen reuse** | Enable unused built-ins: `SecondaryMap`, `EntitySet`, `EntityList`, `ListPool` (4B handle vs 24B `Vec`) across `crates/v16-ir`. |
| **`regalloc2` `0.15.x`** | In `Cargo.toml` | Apache-2.0 w/ LLVM-exc | **Upgrade usage** | Keep `Ion` (Tier-2) + `Checker` + `< 2^24` release guard (`GHSA-grwg-pjfq-cww7`); enable built-in `Algorithm::Fastalloc` (~6× faster Tier-1 RA). |
| **`gimli` `0.34` / `iced-x86` `1.22` / `exarmo-aarch64` `0.4` / `foldhash`** | In `Cargo.toml` / `Cargo.lock` | MIT / Apache-2.0 | **Keep** | Production-grade DWARF `.eh_frame`, dual-ISA decode-verify (`0 INVALID / 0 NOP`), and fast non-crypto hashing. |
| **`Yikai-Liao/asmkit`** *(fork of `asmkit-rs 0.9.0`)* | In `Cargo.toml` (`cdf4511`) | MIT / Apache-2.0 | **Fork & self-fix** | Fixes AArch64 encoding bugs (see §2) and maintains 102-case exhaustive decode oracle. *(Watch `cranelift-assembler-x64` `0.139` only if x64 issues arise; reject `arm64jit` due to ~4-star bus-factor risk.)* |
| **`cranelift-bitset`** | Candidate | Apache-2.0 w/ LLVM-exc | **Adopt if needed** | Standalone `#![no_std]` compact bitset for bytecode liveness (evaluate vs tiny dynamic `Vec<u64>`). |
| **`seqlock` `0.2.0` / `arc-swap` `1.9.5`** | Candidate | MIT / Apache-2.0 | **Adopt selectively** | Small `Copy` version-stamped IC slots and immutable config snapshots (hot path uses `load()` guard only). |
| **`seize` `0.5.1`** | Planned (`S5b`) | MIT | **Adopt (`S5b`)** | Hyaline SMR with default `fast-barrier` (`sys_membarrier` on Linux; `mprotect` fallback on macOS/other Unix). Reclaims Python-free `RetiredBundle` with zero custom `unsafe` SMR ordering in `v16-codepool`/`v16-py` ([`closed-loop-architecture.md`](../closed-loop-architecture.md#3-pillar-3-unified-free-threaded-dispatch-and-seize-smr)); reopen custom Option B only if flamegraph justifies. |
| **`cranelift-isle` `0.139`** | Future (Wave 3+) | Apache-2.0 w/ LLVM-exc | **Adopt Wave 3+** | Verified completely decoupled (`islec` + `Context` trait, zero `cranelift-codegen` dep). Adopt once object/field/memory ops need addressing-mode ISel. |
| **`papaya` `0.2.5`** | Rejected | MIT | **Reject** | Redundant once 3.15t hot path uses TLS cache + `PyUnstable_Code_GetExtra` + cold `RwLock<stria::FlatMap>`. |
| **`dashmap` / `crossbeam-epoch`** | Rejected | MIT | **Reject** | `dashmap` bounces `RwLock` cache lines on concurrent reads; `crossbeam-epoch` has worse p99 latency under stalled threads than QSBR/`seize`. |
| **`cranelift-frontend` / `cranelift-codegen`** | Rejected | Apache-2.0 | **Reject** | Monolithic JIT lock-in violating Architectural Sovereignty (`cranelift-frontend` depends directly on `cranelift-codegen` and still uses Braun 2013). |
| **`egg` / `egglog`** | Rejected | MIT | **Reject (runtime)** | Cyclic equality saturation risks exponential compile-time blowup (borrow single-enode flat-CFG reducer pattern instead). |
| **`dynasm-rs`** | Rejected | **MPL-2.0** | **Reject** | Weak-copyleft license friction + static macro syntax clashes with programmatic regalloc/ISel emission. |

## 2. `Yikai-Liao/asmkit` Fork & Upstream PR Plan

- **Upstream source**: `https://codeberg.org/playXE/asmkit` (`asmkit-rs 0.9.0`, published VCS commit `4fbdb6e6221c4bab471500b8cbcb6eeab1275069`; local unpacked crate source available in Cargo registry if Codeberg returns `504`).
- **Confirmed bugs to fix in `Yikai-Liao/asmkit`**:
  1. **`src/aarch64/encoder.rs:465-479` (`encode_mov_sequence64`)**: When `imm == u64::MAX` (`-1`), all 4 halfwords equal `0xFFFF`, every iteration executes `continue`, and the function returns **`count = 0`** (silently emitting **0 bytes**!). Fix: emit `MOVN | rd` (`movn xd, #0`) when `imm == u64::MAX` (or `count == 0`).
  2. **`src/aarch64/encoder.rs:432-434, 483-504` (`encode_mov_sequence32` / `64`)**: `encode_mov_sequence32` omits `| (x << 31)` on `movn` (and `movk`), hardcoding 32-bit `sf=0` even for 64-bit `x=1` registers; `encode_mov_sequence64` also ignores its `x` parameter.
  3. **Exhaustive AArch64 immediate & branch regression tests**: Port V16's 102-pattern 64-bit immediate symbolic-disasm oracle (`crates/v16-codegen/tests/codegen_verify.rs`) + `b.<cond>` tests directly into `asmkit`'s `cargo test`.
- **V16 integration**:
  - [x] **W1.5a–b (`cdf4511` in `Cargo.toml`)**: `https://github.com/Yikai-Liao/asmkit` pinned in `Cargo.toml` with fixed encoder; keep `aarch64_imm_materialization_oracle` as permanent CI guard and prepare upstream patch for `codeberg.org/playXE/asmkit`.

## 3. Master Open-Source Reference Map (`// Ref:`)

| Repo | Key Paths | Techniques Borrowed |
|---|---|---|
| `v8/v8` | `src/compiler/bytecode-analysis.{h,cc}`, `src/maglev/`, `src/compiler/turboshaft/`, `src/execution/tiering-manager.cc`, `JSDispatchTable` | Single-pass backward liveness + `LoopInfo`, flat-CFG stacked reducers, `CompactInterpreterFrameState`, OSR (`dc8880d4cbe0`), bytecode-scaled tiering, RW data-table PICs. |
| `ruby/ruby` (`zjit/`) | `zjit/src/{hir,hir_type,lir,profile,invariants,state}.rs`, `backend/{x86_64,arm64}/` (`arXiv:2609.01502`) | Pure-Rust dynamic-language SSA HIR, bitfield `hir_type` lattice, decoupled profile/compile thresholds, `invariants.rs` assumptions, `FrameState` side-exits. |
| `bytecodealliance/wasmtime` | `cranelift/codegen/src/egraph/elaborate.rs`, `scoped_hash_map.rs`, `cranelift/isle/`, `UserStackMap` | Single-enode dom-preorder GVN + `loop_stack` LICM, `.isle` ISel, PC-indexed stack maps. |
| `bytecodealliance/regalloc2` | `src/{fastalloc,ion,checker}.rs` | Dual-tier RA (`Fastalloc` + `Ion`) + formal `Checker` + `< 2^24` guard (`GHSA-grwg-pjfq-cww7`). |
| `python/cpython` (3.14/3.15) | `Python/{specialize,optimizer_analysis}.c`, `Objects/{codeobject,funcobject}.c`, `Include/cpython/monitoring.h` | 3.15t `co_tlbc` PEP 659 feedback, `PyFunction_SetVectorcall`, PEP 669 local `JUMP`, `LOAD_FAST_BORROW` (`_PyMem_FreeDelayed` rejected for `CodeUnit` SMR: unexported & skips Rust `Drop`). |
| `tpde2/tpde` | `tpde/` (`arXiv:2505.22610`, May 2025) | Wei 2007 + Kohn 2018 $O(N)$ loop-forest liveness + single-pass baseline blueprint. |
| `JuliaLang/julia` & Graal | `Compiler/src/ssair/EscapeAnalysis.jl`; Stadler PEA (CGO 2014); Morphic (OOPSLA 2026) | Flat-CFG SSA escape lattice + flow-sensitive PEA SROA; borrow+lifetime RC elision. |
