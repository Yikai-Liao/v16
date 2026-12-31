# Adaptive Tier-Up, Warmup Cost Model & `warmup=` Hard Removal

## 1. Current V16 Status & Gaps

| Component | Current Code | Concrete Gap / Lagging Design |
|---|---|---|
| Fixed call threshold & mismatch | `python/v16/_options.py`, `crates/v16-py/src/dispatch.rs` | Python `DEFAULT_WARMUP = 8` while Rust engine defaults to `warmup = 1`! Fixed call count ignores bytecode size, loop trip count, and type/IC stability. |
| User-exposed `warmup=` knob | `python/v16/__init__.py`, `bench/` | Exposing `v16.enable(warmup=...)` forks benchmark/test behavior from production behavior (founder locked: **hard-delete `warmup=`**, zero deprecation shim). |
| Eager attach overhead | `crates/v16-py/src/dispatch.rs` | `attach_function` eagerly scans live functions and patches `vectorcall` before functions are warm; no loop-backedge trigger (single-call `for i in range(10_000_000)` never compiles). |

## 2. Verified 2024–2026 SOTA Design (Red-Team Supersedes Flat `_Py_BackoffCounter`)

- **Why flat CPython `_Py_BackoffCounter` (`pycore_backoff.h`) is NOT sufficient**:
  - Red-team confirmed CPython churned uniform 16-bit counter defaults wildly (`GH-126795` 16 → 4096 for memory bloat; `gh-141786` reset assertion bugs) because a flat counter ignores function size and feedback churn.
- **Locked SOTA Tier-Up Controller**:
  1. **V8 `TieringManager` Bytecode-Size-Scaled Interrupt Budget**:
     - Decrement per-function budget proportional to executed bytecode length / loop backedges rather than flat call count — small tight loops tier up fast, giant cold init functions don't waste compile budget prematurely.
  2. **Feedback/IC Stability Gate + ZJIT Decoupled Profile/Compile Thresholds**:
     - Follow ZJIT (`--zjit-call-threshold=30` / `--zjit-num-profiles=5`) and V8 `TieringManager`: collect stable type/signature profile across a short profile window and defer tier-up while argument signatures or ICs are still churning (prevents premature polymorphic recompiles).
  3. **Exponential Deopt Backoff + 3.15t Single-Flight Compile Guard**:
     - On deopt/invalidation, back off recompile budget exponentially (replacing magic `MAX_RECOMPILES_PER_FN = 8` silent cliff with principled backoff).
     - On 3.15t, guard compilation with an atomic single-flight bit so multiple threads reaching budget on thread-local `co_tlbc` never duplicate compiles.
  4. **Objective Warmup Metrics**: Track `compile_ns`, `cold_call_overhead_ns`, `wasted_compiles` (compiled units with `< K` native returns or immediate deopt), and `time_to_steady_state` in benchmarks (cf. ASPLOS 2025, Blackburn et al., warmup methodology).

## 3. Open-Source References (`// Ref:`)

- `v8/v8`: `src/execution/tiering-manager.{h,cc}` (`FeedbackCell::interrupt_budget_` + IC stability deferral)
- `ruby/ruby`: `zjit/src/profile.rs`, `zjit/src/state.rs` (decoupled profile vs compile thresholds)
- **CoSSJIT (OOPSLA 2025)** (static + speculative tiering signals); **Blackburn et al. (ASPLOS 2025)** (warmup nondeterminism evaluation)

## 4. Concrete 3-PR `[bench-isolation]` Handshake for Hard-Deleting `warmup=`

Because `tools/repo_guard.py` forbids mixing `bench/**` with engine edits in one PR:

Mapped to **`S12a`–`S12c`** in [`closed-loop-architecture.md`](../closed-loop-architecture.md#single-mechanism-vertical-slice-pr-plan) (with `3.15t` single-flight gate landing earlier in `S5c`, mutable/pre-warmup lockout removal in `S11a`–`S11b`, and Level-1 adaptive cooldown/widening in `S11c`):

- [ ] **S12a (`PR-D1`, Engine)**: Land adaptive V8 `TieringManager` bytecode-scaled budget + ZJIT decoupled tier-up inside `crates/v16-py/src/dispatch.rs`, temporarily accepting `warmup=` so `bench/` remains green.
- [ ] **S12b (`PR-D2`, Bench-only, `trusted-bench-governance`)**: Remove all `warmup=...` calls from `bench/**` and decouple legacy `_registry.py` obligation assumptions.
- [ ] **S12c (`PR-D3`, Engine + Tests)**: Hard-delete `warmup=` parameter from `v16.enable()` / `python/v16/_options.py` / Rust FFI so passing `warmup=` raises `TypeError`, with live regression tests.
