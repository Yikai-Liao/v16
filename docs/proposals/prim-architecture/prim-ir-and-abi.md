# `v16::prim` 32-Primitive SSA Middle-End and Standard-Layout ABI

This specification owns decisions **D1** (untyped 32-primitive SSA × 16 `val_rep` tags + Template Instantiation Firewall), **D6** (98.8% `-UPy_BUILD_CORE` core + optional `cpython_core_island.cpp`), and **D7** (`step_cursor` strip transactions × two-tier container algebra × three-domain ownership). See [README.md](README.md) for the naming charter and directory layout.

## 1. Value Representations, Typed Handles `prim::val<T>`, and `16 B` SSA Nodes (`cpp/include/substrate/prim/ir.hpp`)

`<substrate/prim/ir.hpp>` leaks zero `<Python.h>`, `<hwy/highway.h>`, or OS headers. Operations return `result<T>` without C++ exception unwinding:

```cpp
// SPDX-License-Identifier: MIT
#pragma once

#include <concepts>
#include <cstdint>
#include <span>

namespace v16::prim {

enum class val_rep : uint8_t {
    void_      = 0,
    bool_      = 1,
    i8         = 2,  u8  = 3,
    i16        = 4,  u16 = 5,
    i32        = 6,  u32 = 7,
    i64        = 8,  u64 = 9,
    f32        = 10, f64 = 11,
    obj_ref    = 12, // 64-bit host object handle (0 = null)
    exact_acc  = 13, // 512-bit (8 x u64) two's-complement exact integer accumulator
    span_view  = 14, // Managed PEP 3118 / PEP 393 buffer stream token
    locked_tok = 15, // Free-threaded critical-section witness (0 physical registers)
};

struct any_rep {};
struct obj_ref { uint64_t raw; };
struct exact_acc {};
struct span_view {};
struct locked_tok {};

template <typename T>
concept scalar_val =
    std::same_as<T, bool> ||
    std::same_as<T, int8_t>  || std::same_as<T, uint8_t>  ||
    std::same_as<T, int16_t> || std::same_as<T, uint16_t> ||
    std::same_as<T, int32_t> || std::same_as<T, uint32_t> ||
    std::same_as<T, int64_t> || std::same_as<T, uint64_t> ||
    std::same_as<T, float>   || std::same_as<T, double>;

template <typename T>
concept prim_val =
    scalar_val<T> ||
    std::same_as<T, obj_ref>    ||
    std::same_as<T, exact_acc>  ||
    std::same_as<T, span_view>  ||
    std::same_as<T, locked_tok>;

template <typename T = any_rep>
struct val {
    uint32_t id = UINT32_MAX;
    [[nodiscard]] constexpr bool valid() const noexcept { return id != UINT32_MAX; }
    [[nodiscard]] constexpr operator val<any_rep>() const noexcept { return {id}; }
};

enum class ovf_policy : uint8_t {
    wrap                 = 0, // Two's-complement wrap or range-proven non-overflowing
    deopt_on_ovf         = 1, // Branch to cutpoint_id on signed overflow or sign-bit loss
    deopt_on_zero_or_neg = 2, // Branch to cutpoint_id on zero divisor or negative shift count
};

enum class borrow_kind : uint8_t {
    none         = 0, // Must hold an explicit owned reference
    call_arg     = 1, // Anchored on caller vectorcall stack args[0..nargs)
    pinned_const = 2, // Proven immortal for the entire unit lifetime (D3)
    locked_scope = 3, // Uninterrupted val<locked_tok> critical section or thread-exclusive domain
};

// Fixed 16-byte SSA node: 4 nodes pack into one 64-byte cache line
struct alignas(16) prim_node {
    uint8_t  op;        // prim_op (0..31)
    val_rep  rep;       // Output value representation
    uint8_t  subop;     // Arithmetic subop / comparison predicate / cast kind
    uint8_t  policy;    // ovf_policy or memory-order modifier
    uint16_t aux_id;    // cutpoint_id / field_desc_id / target_bb_id
    uint16_t extra_u16; // Extended slot idx or block-edge arg count
    uint32_t lhs;       // Operand 0 or const-pool / edge-arg start offset
    uint32_t rhs;       // Operand 1 or val<locked_tok> witness ID
};
static_assert(sizeof(prim_node) == 16, "prim_node must remain 16 bytes");

template <typename Fn>
decltype(auto) visit_scalar_rep(val_rep rep, Fn&& fn);

} // namespace v16::prim
```


### 1.1 Single-Pass On-the-Fly SSA Builder and Duality Side Table (`cpp/include/substrate/prim/ssa_builder.hpp`)

```cpp
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include "substrate/prim/ir.hpp"

namespace v16::prim {

struct prim_graph;

// 8-byte representation duality projection (Cranelift aegraphs-inspired, zero node bloat).
struct rep_pair {
    uint32_t boxed_id;
    uint32_t unboxed_id;
};
static_assert(sizeof(rep_pair) == 8, "rep_pair must remain 8 bytes");

enum class local_op : uint8_t {
    load           = 0, // Bind ssa_val_id from live named local slot_idx (UnboundLocalError if unbound)
    load_and_clear = 1, // PEP 709 LOAD_FAST_AND_CLEAR: transfer nullable slot_idx -> ssa_val_id (0 if unbound) and clear slot
    store          = 2, // Write nullable ssa_val_id (0 restores unbound; non-null binds object) into live slot_idx
    del            = 3, // Unbind live named local slot_idx (UnboundLocalError if already unbound)
};

inline constexpr uint8_t LOCAL_EV_NONE          = 0u;
inline constexpr uint8_t LOCAL_EV_DEFER_RELEASE = 1u; // 3.14+ fused STORE_FAST_LOAD_FAST: defer old_raw close until load capture

// Cold per-block named-local event record for prim::resume_boxed (0 native machine instructions).
struct local_event {
    uint32_t at_prim_pc; // Execute in resume_graph immediately before node at_prim_pc
    uint32_t ssa_val_id; // Loaded projection node ID (load*) or source value ID (store; UINT32_MAX for del)
    uint32_t bc_offset;  // Bytecode byte offset for line-step observer & UnboundLocalError traceback
    int32_t  py_lineno;  // Python source line (V16_NO_LINE = -1 for synthetic events)
    uint16_t slot_idx;   // Named Python fast-local index [0, co_nlocals)
    local_op op;
    uint8_t  flags;      // LOCAL_EV_NONE or LOCAL_EV_DEFER_RELEASE
};
static_assert(sizeof(local_event) == 20, "local_event must remain 20 bytes");

// Braun et al. (CC 2013) single-pass on-the-fly block-argument SSA builder (~220 SLOC).
class slot_ssa_builder {
public:
    explicit slot_ssa_builder(prim_graph& graph, uint16_t local_count) noexcept;

    void          set_loc(uint32_t bc_offset, int32_t py_lineno) noexcept;
    void          begin_block(uint32_t bb_id) noexcept;
    void          seal_block(uint32_t bb_id) noexcept;
    val<any_rep>  read_local(uint32_t bb_id, uint16_t slot_idx, val_rep rep) noexcept;
    val<obj_ref>  load_and_clear_local(uint32_t bb_id, uint16_t slot_idx) noexcept;
    void          write_local(uint32_t bb_id, uint16_t slot_idx, val<any_rep> v,
                              uint8_t ev_flags = LOCAL_EV_NONE) noexcept;
    void          delete_local(uint32_t bb_id, uint16_t slot_idx) noexcept;
    void          push_eval(uint32_t bb_id, val<any_rep> v) noexcept;
    val<any_rep>  pop_eval(uint32_t bb_id) noexcept;
    void          emit_branch(val<bool> cond, uint32_t t_bb, uint32_t f_bb) noexcept;
    void          emit_jump(uint32_t target_bb) noexcept;
};

} // namespace v16::prim
```

## 2. Middle-End Invariants and Ownership Algebra

1. **Template Instantiation Firewall**: Only four value-algebra components instantiate `<T>` templates (`graph_builder`, constant/range folding with `if constexpr (std::floating_point<T>)` banning IEEE-754 reassociation, `NaN` self-equality, and `-0.0` sign erasure, Highway strip kernels dispatched once outside the strip loop via `visit_scalar_rep`, and `manifest.codec<T>()`). Dominator trees, DCE, GVN, LICM, refcount elision, cutpoint liveness, linear-scan register allocation, and `prim::resume_boxed` operate exclusively on type-erased `val<>` / `prim_node` and a 1-bit register-bank tag (`gpr` vs `fp_vec`).
2. **Two-Phase `Unified64 + reg_alloc` & Flat Tagged Storage (Explicit Pareto Rejections)**: V16 retains its two-phase `Unified64` linear-scan allocator (`768` nodes compiled in `16.2 µs`) rather than TPDE-style single-pass greedy register allocation (which regresses steady-state code under `> 14` live GPRs by `+14%–17.7%` and inflates code size by `+20.7%`), and retains flat tagged contiguous buffers with branchless `csel`/`fcsel` rather than PyPy 4-array `Type-Based Stores` (`2.26x–3.29x` slower). Helper calls carry a compile-time `sync_mask`: `V16_SYNC_NONE` elides `step_cursor` memory stores strictly around C leaves guaranteed never to re-enter Python (`incref_pmost` and `decref_pmost` returning `0u`). Because CPython's free-threaded `_Py_DecRefShared` (`Objects/object.c:374-420`, `Python/brc.c:62-76,118-131`) can drain a detached owner thread's BRC queue and run **unrelated pending finalizers** when releasing an unmerged foreign-thread object (`ob_tid != 0 && ob_tid != _Py_ThreadId()`), `decref_pmost(obj_ref) -> uint32_t` executes **only** queue-free, non-final decrements — returning `0u` on immortals, stock GIL `ob_refcnt > 1` (`--ob_refcnt`), free-threaded owner-thread `ob_tid == _Py_ThreadId() && ob_ref_local > 1` (`--ob_ref_local`), or free-threaded already-merged `ob_tid == 0` (`_Py_REF_MERGED` CAS `shared_count > 1 -> shared_count - 1`) — and on **all other states leaves the reference count untouched and returns `1u`** in `w0`/`eax` so the caller branches (`cbnz w0` / `test eax, eax; jnz`) to a `V16_SYNC_FULL_CURSOR` `decref_cabi(obj_ref)` stub (where post-effect releases are additionally restricted by Theorem 2 to queue-free atomic leaves `{immortal, ob_tid == self, or ob_tid == 0}`). `V16_PRESERVE_MOST` is never applied to FP/SIMD helpers, and `reg_alloc.cpp` explicitly marks Clang's `preserve_most` vector clobbers (`x86_64`: all `xmm0..xmm15`; `arm64`: `v0..v7`, `v16..v31`, and upper 64 bits `v8..v15[127:64]`).
3. **On-the-Fly Block-Argument SSA Sealing & Canonical `local_event` Tape (`prim::slot_ssa_builder`)**: Based on Braun et al. (CC 2013), `<substrate/prim/ssa_builder.hpp>` exposes `set_loc`, `begin_block`, `seal_block`, `read_local`, `load_and_clear_local`, `write_local`, `delete_local`, `push_eval`, `pop_eval`, `emit_branch`, and `emit_jump`, keeping each version-specific `src/v16/lift/py3XX.cpp` under `~170` lines of single-sweep bytecode translation into the canonical `resume_graph` (`16 B` `prim_node`s + per-block `20 B` `local_event` slices `[ev_begin, ev_end)`). Each checked load (`LOAD_FAST`, `LOAD_FAST_CHECK`, `LOAD_FAST_BORROW`, `LOAD_FAST_LOAD_FAST`) calls `read_local`, emitting a distinct `#21 borrow_pin` identity projection `prim_node` (`ssa_val_id`) and `local_op::load`; PEP 709 comprehension entry `LOAD_FAST_AND_CLEAR` (`Python/bytecodes.c:293-296`) calls `load_and_clear_local`, emitting a nullable `obj_ref` projection (`0` when unbound, without raising) and `local_op::load_and_clear` while marking `slot_idx` uninhabited; `STORE_FAST`, `STORE_FAST_MAYBE_NULL`, `STORE_FAST_LOAD_FAST`, and `STORE_FAST_STORE_FAST` (`Python/codegen.c:4918-4931`, `Python/bytecodes.c:336-357`) call `write_local` (`local_op::store`, restoring unbound state when the source `ssa_val_id` holds `0` from `load_and_clear_local`, and setting `LOCAL_EV_DEFER_RELEASE` strictly on the store half of `3.14+` `_PyStackRef` `STORE_FAST_LOAD_FAST` so `old_raw` closes only after the paired load operand is captured, whereas `STORE_FAST_STORE_FAST` across all versions and `3.13` `STORE_FAST_LOAD_FAST` use `LOCAL_EV_NONE` so the first store closes its displaced reference before the second slot is read or written); and `DELETE_FAST` calls `delete_local` (`local_op::del`).

   Run folding, range propagation, GVN, LICM, SROA, unboxing and `stream_kernel` vectorization on a transient `opt_graph` clone in `compile_arena`. Fold `borrow_pin` projections only while retaining their owner requirements. Preserve the [recovery bindings](#resolving-exit-operands) of every `resume_graph` value and named local live at `(resume_prim_pc, resume_ev_idx)`. Never split a `LOCAL_EV_DEFER_RELEASE` pair. Hoisted guards use the preheader's coordinates. Strip exits follow the [commit rule](#strip-legality-and-recovery). The installed `compiled_unit` retains `resume_graph` and `local_events[]` (target `~1 KiB`) with the same 32 primitives for `prim::resume_boxed`.

4. **Representation and identity (`rep_pair_table`).** Index the existing `rep_pair` by the original boxed definition. Several distinct objects may share a numeric SSA value after optimization. Never infer a unique object from that value. For a selection such as `min(a, b)`, keep the winning operand's handle on the same edge when identity is live. Equal values select the first argument. A store of an existing float must install that object even if the displaced float has one reference. If a computed object escapes twice, materialize it once per dynamic definition and reuse its handle. Propagate identity demand backwards from returns, stores, calls, comparisons by identity and exit maps. Pure arithmetic consumers need only the payload.
5. **Two-Tier Borrowing-Compatible Container Algebra**:
   - **Tier 1 (Comprehension deforestation)**

     An eager list completes before its consumer runs. For example, `any([1 // x for x in (1, 0)])` raises where the generator form `any(1 // x for x in (1, 0))` returns `True`. Prove that fusion preserves producer and consumer order wherever observable, including exceptions, callbacks, short-circuiting and finalization. Every exit must recover the live prefix without repeating effects. Use constant space only if the prefix is dead or recoverable from bounded state. Otherwise retain the list and its original evaluation order.
   - **Tier 2 (Homogeneous `PyList` Strip Gather & Allocator-Safe Spine Pre-Sizing)**: Under a per-strip `val<locked_tok>`, `stream_kernel` pipelines 4 loads from `PyListObject::ob_item`, batch-guards `PyLong_Type` + `lv_tag < (3u << _PyLong_NON_SIZE_BITS)` (1- and 2-limb integers `|x| < 2^60` on 30-bit digit builds, decoded branchlessly by widening 30-bit `uint32_t` digits to 64-bit first: `(ndigits == 0 ? int64_t(0) : int64_t(uint64_t(d0) | (ndigits == 2 ? (uint64_t(d1) << 30) : 0ULL)) * sign)`, UBSan/MSan-safe when `ndigits == 0`; `ndigits >= 3` stops at the exact lane) or `PyFloat_Type`, stopping at the first heterogeneous lane via `FindFirstTrue`. Escaping comprehensions pre-allocate `PyList_New(N)` once and box elements through CPython-authentic `PyLong_FromLongLong` / `PyFloat_FromDouble` (truncating `Py_SET_SIZE(list, i)` on `OOM`) — **never** contiguous multi-object custom slabs, which would corrupt `float_dealloc` (`Objects/floatobject.c:241`) and `long_dealloc` (`Objects/longobject.c:3667`) `_Py_FREELIST_FREE(..., PyObject_Free)`.
6. **Ownership and effects.** [Track references across edges](#ownership-across-edges) in dense compile-time side tables indexed by node ID (zero `std::unordered_map`). Keep the `16 B` node, three borrow kinds and existing exit ABI. [Check the resulting graph](#checking-the-result) before lowering.

### Ownership across edges

Python can still own a reference after the last arithmetic use. A list can stay alive after losing the last reference to an element. Track the source binding, the object keeping it valid and the payload used for computation separately. Only the payload follows a numeric simplification.

**Compute demand backwards.** Treat each exit as an edge at its actual operation. Include the remaining evaluation stack, named locals, pending cleanup and handler inputs, virtual fields and owners needed by borrowed values. A value used only by a cold continuation is live at that exit. Count an observable release as a use at its source position.

For an edge from `P` to `S`, take demand just inside `S`, after binding its parameters. Substitute the actual arguments on **this edge** for the demanded parameters in parallel. Keep other dominating values unchanged. Add the edge's own uses. Union these sets at the branch and propagate through the block to a fixed point, including back edges and zero-trip exits. A dense bitset can answer whether a value is needed. Size it from the graph in the compile arena. Keep the ordered argument lists for transfers.

**Account for each owning destination.** On `P -> S(x)` with parameter `y`, the only use may be `return y`. Subtracting successor IDs from predecessor IDs would release `x` on the very edge that transfers it. On `S(x, x)`, two owning parameters need two references even though the bitset contains one value. Move an available `+1` at most once, retain for each uncovered owner and discharge remaining obligations in source order. Use the callee's contract for both outcomes. A helper that steals a reference may consume it even on failure, as [`PyList_SetItem`](https://docs.python.org/3.15/c-api/list.html#c.PyList_SetItem) does. Keep edge-specific actions on the selected edge. Parallel moves must preserve swaps.

Move or cancel reference operations only when every intervening observation, exit and error path agrees with the source, including reference counts visible to other threads, weakrefs, pending queue work and [finalizers](https://docs.python.org/3.15/c-api/refcounting.html#c.Py_DECREF). Preserve the displaced binding until publication and any paired load required by `LOCAL_EV_DEFER_RELEASE`. A final balance of zero cannot prove this ordering.

**Prove the anchor through the last use.** `call_arg`, `pinned_const` and `locked_scope` describe different evidence. Keep a borrow at a join only with a valid anchor on every incoming path for the required interval. Otherwise satisfy the ownership requirement on each incoming edge while its protection still holds, or decline the rewrite. The tag `borrow_kind::none` requires proof of ownership for a non-null value.

- An exact, fully initialized [tuple](https://docs.python.org/3.15/c-api/tuple.html#c.PyTuple_GetItem) held by a live argument can anchor an element through an uninterrupted read. Keep the owner live via `borrow_pin`. For a guarded exact float used only for arithmetic, end the borrow after unboxing. If a concurrent observer can see a missing reference, keep it. Restore required source references before transferring control. The element does not inherit immortality or make its own mutable contents stable.
- For a mutable slot, prove that the **same binding** survives. An aliasing write can drop the [old element](https://github.com/python/cpython/blob/v3.15.2/Objects/listobject.c#L1159-L1177) under the same lock. Preserve a needed object before the write. Invalidate cached slot facts on possible overlap and backing addresses on possible relocation. An owned element keeps neither the address nor the current slot contents valid.
- CPython can [suspend a critical section](https://docs.python.org/3.15/c-api/synchronization.html#python-critical-section-api) and release its lock. At `critical_exit` or `MAY_SUSPEND_CS` (including calls, polls and nested lock acquisition), end all `locked_scope` borrows and discard raw `ob_item` and `PyDictValues*` pointers. Protect operands needed **during** a reentrant operation too. Acquire any required non-null strong reference under protection with `Py_NewRef`. A failed `_Py_TryXGetRef` alone cannot establish absence. Revalidate affected facts after the boundary.
- Track `non_null` separately. A checked local load or `box` proves it on success only. Preserve the unbound sentinel through `load_and_clear` and restoration. Require a dominating proof on every incoming path before dereferencing. A nonzero handle alone gives no lifetime guarantee.

### Resolving exit operands

Keep the original `FrameState` bindings at each `(resume_prim_pc, resume_ev_idx)`. A rewrite may redirect a payload globally only when the replacement has the required representation, is available at every affected use and preserves the source semantics there. A branch-local guard licenses substitutions only on its dominated paths. Keep the original operand elsewhere. Never redirect object identity, ownership, local events or resume coordinates by numeric equality.

For a batch of global replacements, `replace_all_uses_with` can defer updating exit operands. Initialize `next[v] = v` on demand. Record `from -> to` only for distinct current representatives. Append `from` to a retirement list and set `next[from] = to`. Never reuse a retired ID in that batch. Resolve the batch before the first pass that reads those maps, computes liveness or deletes backing definitions.

1. Visit retirements in **reverse replacement order** and set `next[v] = next[next[v]]`. A target was live at replacement time, so any retirement of that target has already been resolved. Node numbering gives no such guarantee.
2. Resolve each affected payload once. Preserve separate bindings even if they now share bits. Include the field versions at that exit. A store to one virtual field leaves its siblings intact. For acyclic virtual objects visit dependencies before parents and reuse each materialized identity. If a cycle or simultaneous loop instances cannot be reconstructed, keep the source allocations.

For `V` IDs, `R` redirects and `S` operand occurrences, this costs `O(V + R + S)` per batch including initialization, plus the cost of proving eligibility. Skip the table for an empty batch. Compare with eager updates on small graphs as well as rewrite-heavy ones. Charge the whole compilation to D2.

### Checking the result

Use the same transfer rules in the analysis and insertion steps of `materialize_ownership`. Have `verify_graph` check the **emitted** actions against successor requirements, including each back edge, exception and resolved exit map. Reject missing owners, stale borrows, unproved dereferences or a release that crosses an observable boundary. [D20](semantic-verification.md#from-a-rule-to-a-particular-compilation) checks the correspondence to the original program independently. See the [ownership witness](verification-and-benchmarks.md#14-ownership-at-a-join).

**Preserve `exit_ok`.** Track `has_side_effect` monotonically and propagate `has_prior_effect` by OR at merges. After a memory, container, attribute or local-slot write, no guard or checked operation may resume before that write or split a fused pair. Encode all live values in the compact varint `slot_map`. Reject frameless `MAY_RUN_PY` after effects. This includes a `release_ref` or replacement in `DICT_INLINE_VAL`, `T_OBJECT_EX` `SLOT_MEMBER` or `LIST_ELEM` unless the displaced value is null or a proven queue-free, container-free atomic leaf (`None`, `bool`, exact `int`, `float`, `str` or `bytes`). For non-null values on free-threaded builds also require immortality, current-thread ownership or a merged state (`_Py_IsImmortal(v) || v->ob_tid == _Py_ThreadId() || v->ob_tid == 0`) under the [decrement contract](#2-middle-end-invariants-and-ownership-algebra). Establish the proof by SSA provenance or a pre-effect slot guard with no intervening suspension or aliasing write.

### Numeric lowering

Keep the source operation and original operand kinds in `resume_graph` until the host can justify a replacement. The shared simplifier consumes range facts from constants, proven bounds and dominating guards. At a merge keep only facts true on every predecessor. An annotation, inline cache or warmup sample can suggest a specialization. Only checked facts authorize it. Apply the same rules to folding, scalar code and strips. The emitter implements the selected operation without choosing Python coercions again.

| Source operation on exact built-ins | Sufficient condition for native lowering | Otherwise |
|---|---|---|
| [Integer compared with float](https://github.com/python/cpython/blob/v3.15.2/Objects/floatobject.c#L356-L500) | Convert the integer to binary64 if exact, for example throughout `[-2**53, 2**53]`. An invariant float also admits the projection below. | Keep both original operands for exact mixed comparison. Preserve unordered NaN behavior. |
| [Integer true division](https://github.com/python/cpython/blob/v3.15.2/Objects/longobject.c#L4601-L4738) | Both operands convert exactly and the divisor is nonzero. Require correctly rounded binary64 division, including the sign of zero. | Let the host round the exact quotient once or raise at the division. Explicit `float(x)` has a different rounding point. |
| [Float power](https://github.com/python/cpython/blob/v3.15.2/Objects/floatobject.c#L687-L803) and math calls | Prove the replacement preserves the called object's behavior, including result type, rounding, exceptional inputs and errors. | Keep the host operation. For example `1 / (x * sqrt(x))` can lose a representable result when the product overflows. A C function returning a double cannot by itself implement Python's integer-returning `math.floor`. |

For unsupported cases use the original host action at its source position under [D5](runtime-and-deopt.md#4-primresume_boxed-continuation-span_guard-raii-and-exc_range-d5), or decline before entry. Never enter a continuation with only the rounded inputs. A pure, total replacement can instead join the existing native block directly. This keeps a local representation choice from forcing a boxed loop suffix.

**Project an invariant threshold once.** For a signed `i64` value `x` and binary64 `f`, classify `f` in the preheader only when its evaluation already dominates the loop and the binding remains valid. For `-2**63 <= f < 2**63`, compute `k = floor(f)` in signed 64 bits. Then `x > f` is `x > k`, and `x == f` is `x == k` only when `f` is integral, otherwise false. Below this interval every `x` is greater. At or above its upper bound none is greater. Equality is false outside the interval. On NaN both predicates are false. Classify before conversion, including infinities. Preserve evaluation of `x` and all loop effects even for constant answers. Use [D20's proof and replay](semantic-verification.md#a-worked-proof-and-a-native-replay) before enabling either lowering.

**Size the reduction from the prefix bound.** For an exact sum starting at zero with at most `2**63 - 1` terms and every accepted `abs(x) < 2**60`, the triangle inequality bounds every prefix by `(2**63 - 1) * (2**60 - 1) < 2**123`. Two 64-bit limbs suffice. This permits a shorter carry chain inside a strip. Sign-extend the committed prefix to the existing 512-bit `exact_acc` layout at an exit. Check each term as it arrives without a pre-scan. Stop before the first unproved term and preserve the index and prefix together. A nonzero start, a mapped product or an unbounded iterator needs its own bound or the general checked path. This argument does not permit reassociating floating-point addition.

### Preserve the operation's rounding points

Vectorize independent map elements under [D7](#strip-legality-and-recovery). Treat the recurrence separately. Trace each observation backwards to its input conversions, arithmetic, rounding and state. The [substrate kernels](../../../cpp/src/substrate/tile_kernels.cpp) include fused multiply-add, several partial sums and a horizontal reduction. Each needs a proof for the selected source operation on **every** target, including scalar tails. Inspect final instructions with contraction disabled for distinct roundings.

Compare a replacement math call to the exact host operation on each supported target. The [`hypot` test](https://github.com/Yikai-Liao/v16/blob/e2343cbc40a13ee2544f18f867a128b70a7bec10/cpp/tests/test_prim_scalar_subst.cpp#L720-L739) accepts a one-ULP difference from `std::hypot` on random inputs. That cannot certify Python result bits. The [implementation](https://github.com/Yikai-Liao/v16/blob/e2343cbc40a13ee2544f18f867a128b70a7bec10/cpp/src/substrate/prim/scalar_eval.cpp#L27-L65) uses different final corrections on x86 and ARM. Require host equivalence, including exceptional pairs and rounding boundaries, before substituting it. Otherwise invoke the original callable.

* A binary32 view can feed binary64 Python operations followed by one narrowing store. Preserve the conversion and its failures. With round-to-nearest ties-to-even, `x = 1 + 2**-27` and `y = 1 - 2**-27` give `x*y - 1 == 0.0`. One fused operation gives `-2**-54`.
* Follow the actual setter. CPython 3.12.10's [array](https://github.com/python/cpython/blob/v3.12.10/Modules/arraymodule.c#L504-L513) uses [argument conversion](https://github.com/python/cpython/blob/v3.12.10/Python/getargs.c#L825-L833) and its [memoryview](https://github.com/python/cpython/blob/v3.12.10/Objects/memoryobject.c#L1942-L1960) uses a C cast for format `f`. In [3.16.0a2+dev](https://github.com/python/cpython/blob/a9b5de416677952acc3539808c727c40569fd02c/Include/patchlevel.h#L23-L30) a finite `1e39` rounding to infinity fails [`PyFloat_Pack4`](https://github.com/python/cpython/blob/a9b5de416677952acc3539808c727c40569fd02c/Objects/floatobject.c#L2021-L2048). [Array assignment](https://github.com/python/cpython/blob/a9b5de416677952acc3539808c727c40569fd02c/Modules/arraymodule.c#L611-L624) propagates `OverflowError`. [Memoryview assignment](https://github.com/python/cpython/blob/a9b5de416677952acc3539808c727c40569fd02c/Objects/memoryobject.c#L2190-L2276) [translates it](https://github.com/python/cpython/blob/a9b5de416677952acc3539808c727c40569fd02c/Objects/memoryobject.c#L1860-L1882) to `ValueError`. Neither writes the failed element. Verify each build. With ties-to-even the next binary64 above `FLT_MAX` rounds back to `FLT_MAX`. A magnitude check can select host execution, never infer the exception.
* A loop of exact float `+=` has one rounded addition per step. The [builtin `sum`](https://docs.python.org/3.12/library/functions.html#sum) can have a hidden correction. In the float phase of [3.12.10](https://github.com/python/cpython/blob/v3.12.10/Python/bltinmodule.c#L2609-L2671) and [3.13.18](https://github.com/python/cpython/blob/v3.13.18/Python/bltinmodule.c#L2674-L2736), a fitting integer adds directly to the high part. [3.14.10](https://github.com/python/cpython/blob/v3.14.10/Python/bltinmodule.c#L2888-L2934) and [3.15.2](https://github.com/python/cpython/blob/v3.15.2/Python/bltinmodule.c#L2974-L3020) feed its conversion through the compensated update. Thus `sum([1e16, 1, -1e16])` gives `0.0` on the former and `1.0` on the latter under these implementations. The all-float variant with `1.0` gives `1.0` on both. Verify the actual build, including fast-sum availability. Never select by minor number alone.

**Carry the unfinished operation.** Resolve the actual callable, start, input protocol and phase. At a legal internal boundary carry the iterator position, any already fetched item and its ownership, phase and full accumulator, including both binary64 components in the float phase. Use existing SSA values and recovery bindings. Rounding the prefix `[1e16, 1.0]` to one float and calling `sum` again on `[-1e16]` with that start loses the correction. Preserve the host's exact phase transitions, subtype dispatch, nonfinite and signed-zero finalization and errors. There is no public resume-at-correction API. Finish in a verified continuation or leave the whole call to CPython before consuming anything. Never move consumption into an eager producer without the separate fusion proof.

**When can a tree replace ordered addition?** [LLVM's vectorizer](https://llvm.org/docs/Vectorizers.html#reductions) distinguishes ordered and reordered reductions. On x86 use the existing range facts to prove an exact case. Consider an unobserved group of exact floats starting in the float phase with zero correction, binary64 ties-to-even and no negative zero inputs or starting value. Let the starting high part and terms be integer multiples `m[i] * 2**k` with a common `-1022 <= k <= 970`. Require `sum(abs(m[i])) <= 2**53` including the start. A static term bound times the group length can suffice. Check it without evaluating effects or scanning future elements.

Every subtree and ordered prefix then has a coefficient of magnitude at most `2**53`. Each nonzero result is normal, finite and exactly representable. The subtraction in the [compensation step](https://github.com/python/cpython/blob/v3.15.2/Python/bltinmodule.c#L2838-L2859) recovers the negated other operand exactly, so the correction stays zero. Exact cancellation gives positive zero. A vector tree using each term once can therefore return the same high part and zero correction at the next boundary. Start with a known narrow integer range converted exactly to binary64, optionally scaled exactly by a common power of two. Derive the group bound from existing facts. Defer more general inference until it pays for itself. Keep the original observation order and floating-point flags. Without the proof keep the ordered recurrence, even when the map vectorizes.

### Strip legality and recovery

`span_acquire` classifies addresses. `stream_kernel` must also prove that the chosen load/store schedule preserves data dependencies and the first observable failure in scalar order. Even identical in-place views can read a value written earlier in the same iteration. Forward that value or keep scalar order. Exclude operations that could expose speculative stores or faults from later lanes.

For a strip starting at global index `base`, let `lane` be the first failing lane. The prefix transaction may commit the preceding `lane` iterations and their accumulator state, then resume at `bb_scalar_hdr(base + lane)`, **only if the failing iteration has committed no effects and has no pending error**. A source store before a failed division guard can be deferred to this scalar retry only if it has not been published and all dependencies on it were preserved. Once published, the exit needs the precise post-store `(resume_prim_pc, resume_ev_idx, slot_map)`. A header restart would repeat the store.

If that proof fails, choose scalar code before the strip. If scalar code also lacks a valid continuation, reject native entry. Apply the same rule to lists and buffers.

## 3. Six-Category 32 Untyped Orthogonal Primitives (`cpp/include/substrate/prim/ops.def`)

The 32 primitives serve simultaneously as the **Unified64 lowering IR** and the **single-pass `prim::resume_boxed` execution semantics**:

| # | `prim_op` | C++20 Typed Builder Signature | Middle-End Rewrite & `resume_boxed` Contract | Native Lowering Contract |
| :- | :--- | :--- | :--- | :--- |
| 1 | `constant` | `constant<T>(v) -> val<T>` | Const-pool dedup; immortal `obj_ref` constants bypass RC | Immediate or PC-relative load |
| 2 | `unary` | `unary<T>(kind, val<T>, policy) -> val<T>` | `neg, bit_not, abs, sqrt`; signed `neg` catches `INT64_MIN` -> `cutpoint_id` | Single instruction (+ `b.vs` / `jo`) |
| 3 | `binary` | `binary<T>(kind, val<T>, val<T>, policy) -> val<T>` | `add, sub, mul, div_ieee, bit_and, bit_or, bit_xor, shl, shr` under [numeric lowering](#numeric-lowering). Use `wrap` only with the required range proof | Integer ALU / `adds+b.vs`; float `fadd/fsub/fmul/fdiv` |
| 4 | `divmod_floor` | `divmod_floor<T>(kind, val<T>, val<T>, cutpoint_id) -> val<T>` | Python floor `//` and divisor-signed `%`; **integer `rhs == 0` and float `rhs == ±0.0` (`Objects/floatobject.c:587-679`) branch to `cutpoint_id` to raise `ZeroDivisionError`, while integer `INT64_MIN // -1` branches to `cutpoint_id` for arbitrary-precision `PyLong` overflow continuation (`2**63`, remainder `0`)**; nonzero float uses `_float_div_mod` (`1.0 // 0.1 == 9.0`, `-0.0` sign preserved) | Branchless sign-adjusted integer div; `fcmp/ucomisd ±0.0 -> cutpoint_id` + `noexcept` `_float_div_mod` leaf |
| 5 | `compare` | `compare<T>(pred, val<T>, val<T>) -> val<bool>` | First-class `val<bool>` for signed, unsigned and IEEE-754 predicates after [mixed operand legalization](#numeric-lowering) | Fuses with `guard_pred` / `region_branch` into `cmp/fcmp + b.cc` |
| 6 | `select` | `select<T>(val<bool>, val<T>, val<T>) -> val<T>` | Pure ternary select; constant condition or identical arms fold | `csel / fcsel` (`cmovcc / blendv`) |
| 7 | `cast` | `cast<To, From>(kind, val<From>, cutpoint_id) -> val<To>` | Four disjoint subops: ① `widen_exact` (**strictly lossless injections only**: `bool/i8..i32 -> i64/f64`, `u8..u32 -> i64/u64/f64`, `i8..u64 -> exact_acc`, `f32 -> f64`); ② `int_to_float_ieee` (`i64/u64 -> f64/f32` per `Objects/longobject.c:3567`); ③ `narrow_checked` (bounds, `i64<->u64` sign/MSB, `exact_acc` 512-bit carry, or a [host-specific narrowing failure](#preserve-the-operations-rounding-points) -> `cutpoint_id`); ④ `bitcast` | Zero/sign extend, `scvtf/ucvtf`, range and carry guards |
| 8 | `unbox` | `unbox<T>(val<obj_ref>, cutpoint_id) -> val<T>` | Pure scalar read; binds `rep_pair_table`; type mismatch or multi-word `PyLong` > `int64` -> `cutpoint_id` | Position-independent ALU decode from `int_layout_desc` / `field_desc` (zero object-code scraping) |
| 9 | `box` | `box<T>(val<T>) -> val<obj_ref>` | Lazy boxing sunk to true escape edges or cutpoints; reuses the original definition's dominated `rep_pair_table` handle | Calls `box_fn` (`OOM` returns `0` -> exception unwind) |
| 10 | `depend_watch` | `depend_watch(watch_tok) -> void` | Zero-instruction compile-time assumption bound to `dep_epoch` | **0 hot instructions** |
| 11 | `guard_pred` | `guard_pred(val<bool>, cutpoint_id) -> void` | Idempotent predicate guard (type, flags, `PyDictValues::valid`, `ult` bounds); GVN + LICM | `cmp/tst/cbz + b.cc cold_stub` |
| 12 | `guard_epoch` | `guard_epoch(base, desc_id, exp, cutpoint_id) -> void` | Monotone version guard (`tp_version_tag`, `dk_version`); LICM-hoisted to `preheader` | Sized load (`acquire` if needed) `+ cmp + b.ne` |
| 13 | `load_field` | `load_field<T>(base, desc_id, mem_opts) -> val<T>` | Alias-isolated (`OBJ_TYPE, SLOT_MEMBER, DICT_INLINE_VAL`); `3.13t+` `VOLATILE` requires `val<locked_tok>` (`Py_NewRef`) or `_Py_TryIncrefCompare` with locked `Py_NewRef` fallback | Inline offset load (`ldar` on ARM64 `ACQUIRE`) or `pmost` helper |
| 14 | `store_field` | `store_field<T>(base, desc_id, val<T>, mem_opts)` | Store-to-load forwarding & DSE within `alias_domain`; `VOLATILE` requires `val<locked_tok>` | Sized store (`stlr` on ARM64 `RELEASE`) |
| 15 | `load_indexed` | `load_indexed<T>(base, idx, desc_id, mem_opts) -> val<T>` | Isolates `TUPLE_ELEM, LIST_ELEM, RAW_BUFFER`; `3.13t+` `LIST_ELEM` requires `val<locked_tok>` and [protects surviving elements](#ownership-across-edges) before invalidation | Scaled indexed load |
| 16 | `store_indexed` | `store_indexed<T>(base, idx, desc_id, val<T>, mem_opts)` | Indexed store without clobbering `OBJ_TYPE` or `LIST_HDR` | Scaled indexed store |
| 17 | `alloc_virt` | `alloc_virt(shape_id, slots) -> val<obj_ref>` | Allocates non-escaping aggregate with unique `virt_obj_id`; SROA promotes fields to registers | **0 instructions, 0 heap allocations** when unescaped |
| 18 | `commit_virt` | `commit_virt(vref, ctor_id, fields) -> val<obj_ref>` | Materializes host object at escape edge and rebinds downstream cutpoint references to `virt_obj_id` (**preserves `a is b`**) | Host constructor + inline slot writes |
| 19 | `retain_ref` | `retain_ref(val<obj_ref>) -> val<obj_ref>` | Refcount `+1` for an owning destination. Elide only under the [edge and observation rules](#ownership-across-edges) | GIL non-debug: 3-instruction inline offset sequence; `3.13t+` / `Py_DEBUG`: `incref_pmost` |
| 20 | `release_ref` | `release_ref(val<obj_ref>) -> void` | Refcount `-1` on proven queue-free atomic-leaf `obj_ref` (or pre-`has_side_effect` guarded value); `decref_pmost` completes alive non-BRC decrements (`0u`, `V16_SYNC_NONE`) and returns `1u` untouched on `rc == 1` or unmerged cross-thread states, branching to `V16_SYNC_FULL_CURSOR` `decref_cabi` | GIL non-debug: inline `rc > 1` dec + cold `cabi` `decref_cabi`; `3.13t+` / `Py_DEBUG`: `decref_pmost` + `cbnz w0` / `jnz` cold `decref_cabi` |
| 21 | `borrow_pin` | `borrow_pin(v, owner) -> val<obj_ref>` | Keeps the [anchor](#ownership-across-edges) live through uninterrupted use. Invalidate the borrow on loss of its binding or protection | **0 machine instructions** |
| 22 | `critical_enter` | `critical_enter(a, opt_b, slot) -> val<locked_tok>` | Single/dual `PyCriticalSection` (sets `host_res_base->cs_active[slot] = 1`; killed at `MAY_SUSPEND_CS`) or `3.15t+` dynamic uniquely-referenced witness `ob_tid == _Py_ThreadId() && ob_ref_local == 1 && ob_ref_shared == 0` (sets `cs_active[slot] = 0`; `ob_ref_local == 1` elided only for non-escaping fresh allocations) | 3-field header check (`cs_active = 0`) vs `enter1/2` (`cs_active = 1`); **0 instructions** on GIL |
| 23 | `critical_exit` | `critical_exit(val<locked_tok>) -> void` | Closes `val<locked_tok>`; Verifier enforces 1-to-1 pairing | `exit1/2` on `3.13t+`; **0 instructions** on GIL |
| 24 | `region_branch` | `region_branch(val<bool>, t_bb, f_bb, t_args, f_args)` | Block-argument conditional branch (replaces fragile Phi nodes) | Conditional branch + parallel edge moves |
| 25 | `region_jump` | `region_jump(target_bb, args)` | Unconditional jump and loop backedge join | Direct branch or fallthrough |
| 26 | `call_direct` | `call_direct<T>(target, args) -> val<T>` | 4-slot `sig_table` unboxed direct call + `2<=k<=4` `tuple_ret_abi`; pins acyclic `callee_unit->pin_count` and registers reverse `callee_meta->direct_callers[]` invalidation cascade (+ callee prologue `detached` check); recursive SCCs use `try_pin_unit` | Direct `bl / call` (or atomic slot `blr` for recursion) |
| 27 | `call_frame_pure` | `call_frame_pure<T>(fn, eff, args, cutpoint_id) -> val<T>` | **Restricted to `noexcept` frame-independent internal / `libm` / Tessera C leaves**; `c_profilefunc` or `C_CALL` routes whole call to `interp_vectorcall` | Standard C ABI call |
| 28 | `safepoint_poll` | `safepoint_poll(cutpoint_id) -> void` | Polls `eval_breaker != clean_eval_breaker` (`3.12` quantum/signal check) AND local `code->_co_monitoring`; clears `locked_scope` borrows; after `_Py_HandlePending`, re-checks observation AND `!unit->detached && unit->expected_dep_epoch == meta->dep_epoch` | 2–4 instructions on backedge |
| 29 | `deopt_continue` | `deopt_continue(cutpoint_id, fault) -> !` | Jumps via same-subpage micro-stub to slab-head spill trampoline -> seeds `cursor->{active_cs_mask, active_span_mask, host_res_base}` from `cutpoint_desc`, unlocks `active_cs_mask` LIFO, hands `active_span_mask` to `span_guard`, materializes `virt_obj_id` singletons, runs `prim::resume_boxed` | Same-subpage cold micro-stub (`x16` on ARM64 / `r10` on x86-64) |
| 30 | `span_acquire` | `span_acquire(owner, spec, cutpoint_id) -> val<span_view>` | Acquires 1D PEP 3118 buffer into `streams[k]` (`k < 4`), verifies `format`/`itemsize == elem_size`, output `!READONLY`, and equal `elem_count`, and classifies pairwise address overlap across every `(write_stream, other_stream)` pair via signed `[min_addr, max_addr + elem_size)` disjointness or exact same-base unit-stride equal-width in-place aliasing | `PyObject_GetBuffer` + `ndim`/format/writability, signed-interval disjointness, and same-width in-place check |
| 31 | `span_release` | `span_release(val<span_view>) -> void` | Releases `Py_buffer` and clears `active_span_mask` bit (deopt transfers remaining bits to `span_guard`) | `PyBuffer_Release(&buf_slot)` |
| 32 | `stream_kernel` | `stream_kernel<T>(dag_id, ins, out) -> val<T>` | **Unified 3-Way Entry Routing & Strip-Prefix Relay**: when [strip legality](#strip-legality-and-recovery) and pairwise write-alias safety hold, every `write_stream` is element-aligned positive unit stride, and every read stream has `stride >= 0` (`stride == 0` hoisted as splat), all-unit-stride aligned streams run contiguous SIMD (`FULL_SIMD` / `INPLACE_SIMD`) while **element-aligned integral-multiple** positive non-unit read strides (`stride > elem_size && (stride % elem_size) == 0 && (uintptr_t(ro_base) % elem_size) == 0` with `(elem_count - 1) * (stride / elem_size)` in signed `GatherIndex` range, e.g. `16 B` `mv[::2]` on `8 B` `f64`) run **`STRIDED_GATHER`** (`hn::GatherIndex`); all other valid PEP 3118 views (non-integral byte strides such as `9 B` on `8 B` elements, unaligned bases, shifted/mixed-width overlaps, `stride < 0` such as `mv[::-1]`, non-unit write strides, or gather-index overflow) branch at entry to **byte-accurate `std::memcpy`-loaded unboxed native `bb_scalar_hdr(idx = 0)`** (`HAZARD_SCALAR`); use `FindFirstTrue + StoreN(lane)` only for legal prefix transactions (`512-bit exact_acc`; zero non-associative float `+=` reassociation) | Highway `1.4.0` contiguous / `GatherIndex` strip kernel or byte-accurate unboxed `bb_scalar_hdr(0)`; `ALLOW_THREADS` across `>= 65536` buffer strips |

## 4. Dual-Language Standard-Layout Binary ABI (`cpp/include/substrate/abi.hpp`)

```c
// SPDX-License-Identifier: MIT
#ifndef V16_SUBSTRATE_ABI_H
#define V16_SUBSTRATE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#  define V16_ALIGNAS(N)          alignas(N)
#  define V16_ALIGNOF(T)          alignof(T)
#  define V16_STATIC_ASSERT(C, M) static_assert(C, M)
extern "C" {
#else
#  define V16_ALIGNAS(N)          _Alignas(N)
#  define V16_ALIGNOF(T)          _Alignof(T)
#  define V16_STATIC_ASSERT(C, M) _Static_assert(C, M)
#endif

#if defined(__clang__) && (defined(__aarch64__) || defined(__x86_64__))
#  define V16_PRESERVE_MOST __attribute__((preserve_most))
#else
#  define V16_PRESERVE_MOST
#endif

#define V16_ABI_VERSION UINT32_C(1901) // exc_range now stores byte offsets, depth and lasti
#define V16_REP_COUNT   16U
#define V16_MAX_STREAMS 4U
#define V16_HOT_SLOTS   16U
#define V16_MAX_LOCALS  1024U

enum {
    V16_FAULT_NONE       = 0u,
    V16_FAULT_CALLEE_EXC = 1u // Specialized call_direct returned V16_STATUS_EXC: dispatch active PyErr without re-invoking callee
};
typedef union v16_val_slot {
    int64_t  i64;
    uint64_t u64;
    double   f64;
    uint64_t obj_ref;
    uint64_t exact_limbs[8];
} v16_val_slot;
V16_STATIC_ASSERT(sizeof(v16_val_slot) == 64, "v16_val_slot must be 64 bytes");

enum {
    V16_STREAM_CONTIGUOUS             = 1u << 0, // stride == (ptrdiff_t)elem_size (> 0)
    V16_STREAM_READONLY               = 1u << 1,
    V16_STREAM_EXACT_INPLACE_ALIAS    = 1u << 2, // rw_base == ro_base && out_elem_size == in_elem_size && out_stride == elem_size && in_stride == elem_size
    V16_STREAM_STRIDED_GATHER_SAFE    = 1u << 3, // Pairwise alias-safe, write unit-stride, read stride > elem_size && (stride % elem_size) == 0 && aligned ro_base within GatherIndex range
    V16_STREAM_SHIFTED_HAZARD_OVERLAP = 1u << 4  // Non-integral byte stride, misaligned base, shifted/mixed-width overlap, stride < 0, non-unit write stride, or gather overflow -> bb_scalar_hdr(0)
};

typedef struct v16_stream_view {
    const uint8_t *ro_base;
    uint8_t       *rw_base;
    ptrdiff_t      stride;
    size_t         elem_count;
    uint8_t        elem_kind;
    uint8_t        elem_size;
    uint8_t        stream_flags;
    uint8_t        reserved_u8;
    uint32_t       reserved_u32;
} v16_stream_view;
V16_STATIC_ASSERT(sizeof(v16_stream_view) == 40, "v16_stream_view must remain 40 bytes");

typedef struct v16_step_cursor {
    V16_ALIGNAS(64) uint32_t prim_pc;
    uint16_t         exit_kind;
    uint16_t         fault_kind;
    size_t           committed_idx;        // Global index of first incomplete iteration
    size_t           total_count;
    size_t           strip_quantum;
    uint64_t         wide_slot_mask;
    uint32_t         assigned_mask_lo;
    uint32_t         ext_locals_count;
    uint8_t          cursor_flags;
    uint8_t          stream_count;
    uint16_t         active_cutpoint_id;
    uint16_t         active_cs_mask;         // Seeded from cutpoint_desc.active_cs_mask; cleared LIFO on unlock
    uint16_t         active_span_mask;       // Seeded from cutpoint_desc.active_span_mask; cleared per span_release / ~span_guard
    double           fault_f64;
    v16_val_slot    *ext_locals;
    uint8_t         *ext_assigned;
    v16_stream_view  streams[V16_MAX_STREAMS];
    v16_val_slot     slots[V16_HOT_SLOTS];
    void            *host_res_base;          // Points to activation's frame block holding live PyCriticalSection & Py_buffer[V16_MAX_STREAMS]
    uint64_t         virt_materialized_mask; // 1-bit-per-virt_obj_id singleton materialization tracker
} v16_step_cursor;
V16_STATIC_ASSERT(V16_ALIGNOF(v16_step_cursor) == 64, "v16_step_cursor must have 64B alignment");
V16_STATIC_ASSERT(offsetof(v16_step_cursor, ext_locals) == 64, "ext_locals must stay at offset 64");
V16_STATIC_ASSERT(offsetof(v16_step_cursor, slots) == 240, "slots must stay at offset 240");
V16_STATIC_ASSERT(sizeof(v16_step_cursor) == 1280, "v16_step_cursor must have deterministic 1280B size");

typedef struct v16_virt_obj_plan {
    uint16_t virt_obj_id;
    uint16_t ctor_desc_id;
    uint16_t field_start;
    uint16_t field_count;
} v16_virt_obj_plan;

typedef struct v16_cutpoint_desc {
    uint32_t cutpoint_id;
    uint32_t resume_prim_pc;
    uint32_t resume_ev_idx;   // First uncommitted local_event index in resume_graph::local_events[]
    uint32_t bc_offset;       // Original byte offset of the source operation at this exit
    uint32_t active_cs_mask;
    uint32_t active_span_mask;
    uint32_t slot_map_offset; // Offset into compiled_unit's compact ZJIT-style varint slot_map byte stream
    uint16_t virt_obj_count;
    uint16_t slot_count;
    const v16_virt_obj_plan *virt_plans;
} v16_cutpoint_desc;
V16_STATIC_ASSERT(sizeof(v16_cutpoint_desc) == 40, "v16_cutpoint_desc must remain 40 bytes");

// Original code object's byte offsets, independent of graph rewrites.
typedef struct v16_exc_range {
    uint32_t start_bc_offset;  // inclusive
    uint32_t end_bc_offset;    // exclusive
    uint32_t handler_bb_id;
    uint16_t stack_depth;      // retained evaluation stack prefix
    uint8_t  push_lasti;       // 0 or 1
    uint8_t  reserved;         // zero
} v16_exc_range;
V16_STATIC_ASSERT(sizeof(v16_exc_range) == 16, "v16_exc_range must remain 16 bytes");

typedef struct v16_sig_key {
    uint8_t  arity; // co_argcount > 255 rejected at admission (V16_REJECT_LOCALS_OR_BC_TOO_BIG)
    uint8_t  call_flags;
    uint16_t overflow_hash; // Candidate filter only, verify the full tail before selecting an ABI
    uint32_t first8_reps;
} v16_sig_key;
V16_STATIC_ASSERT(sizeof(v16_sig_key) == 8, "v16_sig_key must remain 8 bytes");

typedef enum v16_binding_kind {
    V16_BIND_DISABLED      = 0,
    V16_BIND_INLINE_OFFSET = 1,
    V16_BIND_HELPER_FN     = 2
} v16_binding_kind;

typedef struct v16_field_desc {
    int32_t  byte_offset;
    uint8_t  byte_width;
    uint8_t  alias_domain;
    uint8_t  mutability;
    uint8_t  mem_order;
} v16_field_desc;

typedef struct v16_int_layout_desc {
    int16_t  lv_tag_offset;
    int16_t  ob_digit0_offset;
    uint8_t  non_size_bits; // _PyLong_NON_SIZE_BITS == 3 across CPython 3.12 ~ 3.16+ (verified at init)
    uint8_t  sign_mask;
    uint8_t  digit_shift;
    uint8_t  enabled;
} v16_int_layout_desc;

typedef void     (*v16_pmost_unary_fn)(uint64_t obj_ref) V16_PRESERVE_MOST;
typedef uint32_t (*v16_pmost_decref_fn)(uint64_t obj_ref) V16_PRESERVE_MOST;
typedef void     (*v16_cabi_unary_fn)(uint64_t obj_ref);

typedef struct v16_rc_contract {
    uint8_t             is_free_threaded;
    uint8_t             inline_binding;
    int16_t             refcnt_offset;
    uint8_t             refcnt_width;
    uint8_t             pad_u8[3];
    uint32_t            immortal_bit_check;
    v16_pmost_unary_fn  incref_pmost;
    v16_pmost_decref_fn decref_pmost; // Queue-free alive decrement -> 0u; leaves rc==1 or unmerged foreign-thread objects untouched -> 1u
    v16_cabi_unary_fn   incref_cabi;
    v16_cabi_unary_fn   decref_cabi;  // Standard C-ABI Py_DECREF stub reached at V16_SYNC_FULL_CURSOR when decref_pmost returns 1u
} v16_rc_contract;

#ifdef __cplusplus
} // extern "C"

namespace v16::prim {
using val_slot        = ::v16_val_slot;
using stream_view     = ::v16_stream_view;
using step_cursor     = ::v16_step_cursor;
using virt_obj_plan   = ::v16_virt_obj_plan;
using cutpoint_desc   = ::v16_cutpoint_desc;
using exc_range       = ::v16_exc_range;
using sig_key         = ::v16_sig_key;
using binding_kind    = ::v16_binding_kind;
using field_desc      = ::v16_field_desc;
using int_layout_desc = ::v16_int_layout_desc;
using pmost_unary_fn  = ::v16_pmost_unary_fn;
using pmost_decref_fn = ::v16_pmost_decref_fn;
using cabi_unary_fn   = ::v16_cabi_unary_fn;
using rc_contract     = ::v16_rc_contract;
} // namespace v16::prim
#endif
#endif // V16_SUBSTRATE_ABI_H
```
