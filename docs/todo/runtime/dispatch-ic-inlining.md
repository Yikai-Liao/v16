# Dispatch, W^X-Safe Data-Table PICs & Speculative Inlining

## 1. Current V16 Status & Gaps

| Component | Current Code | Concrete Gap / Lagging Design |
|---|---|---|
| Hot dispatch cache | `crates/v16-py/c_island/py315.c`, `crates/v16-py/src/dispatch.rs` | Single global 256-slot direct-mapped `g_hot_cache` with one global `g_hot_epoch`. Any unrelated dict mutation, GC destroy, or invalidation calls `hot_bump()`, flushing all 256 slots globally; thrashes past 256 hot `(fn, sig)` pairs. |
| Result boxing | `crates/v16-py/src/dispatch.rs` | `box_result` allocates fresh `PyLong`/`PyFloat`/`PyTuple` on every call without reusing CPython `small_ints` fast path. |
| Calls & attribute ICs | `crates/v16-py/src/lifter.rs` | `emit_call` only handles `abs`/`int`/`float`/`range`/7 `math.*` intrinsics; **zero** callsite PICs, **zero** direct native-to-native calls, **zero** speculative inlining (`clbg_spectral_norm` stays at ~2.8–3.1× because outer loops call 2-line `_eval_a` through CPython). `LOAD_ATTR` only handles `math.<attr>`. |

## 2. Hard V16 W^X Collision (Critical Red-Team Catch!)

- **NEVER implement in-place code-patching PICs**:
  1. `crates/v16-codepool/src/os_wx.rs` permanently seals Linux RX code pages with `F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE` before `mmap(..., PROT_READ | PROT_EXEC)` — **no writable alias exists**.
  2. On Apple Silicon ARM64, `pthread_jit_write_protect_np` is thread-local only, and ARM64 **CMODX** only permits atomic concurrent patching for single 32-bit `b`/`bl`/`nop` instructions (multi-instruction guards/64-bit addresses tear; `CTR_EL0.DIC == 0` requires `dc`/`ic ivau` + `dsb ish` + `isb`).

## 3. Verified 2024–2026 SOTA Design (W^X-Safe)

1. **V8 `JSDispatchTable`-Style RW Data-Table Indirect PICs**:
   - Keep RX machine-code pages **100% permanently immutable**.
   - Place mutable monomorphic/polymorphic IC entries `(guard_tag / tp_version_tag, offset_or_target_ptr, epoch)` in a separate **`RW-` data table** indexed by callsite/attr-site ID, updated via atomic acquire/release stores.
   - Zero W^X violation, zero ARM64 I-cache invalidation storms, naturally safe on 3.15t.
2. **Global Assumptions & Guarded Speculative Inlining (`ZJIT invariants.rs`)**:
   - Generalize V16's `WatchedEpoch` (`PyDict_Watch` + `PyFunction_Watch`) into ZJIT-style assumption sets (`invariants.rs`): function-code / dict-key / type-MRO epoch guards.
   - Inline small monomorphic Python callees (e.g., `_eval_a` inside `_eval_a_times_u`) directly into the caller's SSA CFG guarded by callee-identity + epoch checks, falling back to a side-exit (`FrameState`) on assumption invalidation.
3. **Direct Native-to-Native Fast Calls**:
   - For non-inlined scalar/object Python callees whose target is verified via data-table IC, jump directly to the callee's authoritative typed native entry ABI defined in [`closed-loop-architecture.md`](../closed-loop-architecture.md#4-pillar-4-orthogonal-primir-linear-object-ownership-and-jitoutcome-abi) (`S7` register-pair `#[repr(C)] struct JitOutcome { pub status: i64, pub ret0: u64 }`, never the pre-`S7` `i32` + `out_bits` pointer signature) without boxing arguments or re-entering `vectorcall_trampoline`. Direct and trampoline callers must observe identical success value, deopt site, and exception status on both ISAs.

## 4. Open-Source References (`// Ref:`)

- `v8/v8`: `JSDispatchTable` indirect dispatch handle architecture
- `ruby/ruby`: `zjit/src/invariants.rs`, `zjit/src/profile.rs`, `zjit/src/hir.rs` (guarded monomorphic inlining & assumption invalidation)
- `facebookincubator/cinderx`: `Jit/hir/{ops.h,hir.h,hir.cpp}` (`HIRBuilder` shadowcode IC → typed SSA HIR)
- `oracle/graalpython`: `ReadAttributeFromObjectNode`, `LookupAttributeInMRONode` (`MroShape` polymorphic IC state machine)

## 5. Concrete TODO Slices

- [ ] **S5a / S11c**: Land per-function `AtomicU64` anchor epoch (`S5a`) and adaptive `MonoIC -> PolyDataIC -> GenericCall` widening (`S11`) per [`closed-loop-architecture.md`](../closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan); evaluate >256-slot L1/L2 sizing & `small_ints` boxing under `[bench-isolation]`.
- [ ] **W3-d (requires guarded publication, ownership and precise exits)**: Implement RW data-table indirect PICs for `LOAD_ATTR` / `STORE_ATTR` / `CALL` (zero RX code patching, preserving `F_SEAL_WRITE` W^X).
- [ ] **W3-e (requires typed entry, dependency invalidation and precise exits)**: Add direct native-to-native calls using the `S7` `JitOutcome` typed entry ABI + ZJIT-style epoch-guarded speculative inlining for small Python callees.
