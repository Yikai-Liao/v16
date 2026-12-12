# `v16::prim` 32-Primitive SSA Middle-End and Standard-Layout ABI

This specification owns decisions **D1** (untyped 32-primitive SSA × 16 `val_rep` tags + Template Instantiation Firewall), **D6** (host ABI with private operations confined to `cpython_core_island.cpp`), and **D7** (`step_cursor` strip transactions × two-tier container algebra × three-domain ownership). See [README.md](README.md) for the naming charter and directory layout.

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

### One lifter for different hosts

Keep CPython knowledge in `v16::py`. One build-selected adapter consumes the authoritative instruction walk, including extended operands, inline-cache widths, source positions, exception ranges and host-specific stack and ownership rules. Validate the exact build and executable form. [`PyCode_GetCode`](https://docs.python.org/3.12/c-api/code.html#c.PyCode_GetCode) alone need not expose what CPython executes. Never treat a specialized cache entry as an enduring proof.

The adapter invokes the same typed `slot_ssa_builder` actions with the actual byte offsets and ordering. Keep no intermediate opcode stream. Place an action in the common lifter only when the input, result, ownership, observation and failure contracts agree. A new minor must demonstrate equivalence or supply the differing action. Decline an unknown transition before executing the function. As in [Deegen](https://arxiv.org/abs/2411.11469) and [weval](https://cfallin.org/pubs/pldi2025_weval.pdf), specialize common semantics with known inputs. Here the specialization is build-time adapter selection and the existing builder, with no new generator or interpreter.

For a local store followed by a load, [3.12.10](https://github.com/python/cpython/blob/v3.12.10/Python/bytecodes.c#L197-L216) composes two instructions. [3.13.18](https://github.com/python/cpython/blob/v3.13.18/Python/bytecodes.c#L274-L288) uses a packed operand and does `SETLOCAL` before loading. [3.14.10](https://github.com/python/cpython/blob/v3.14.10/Python/bytecodes.c#L365-L393) and [3.15.2](https://github.com/python/cpython/blob/v3.15.2/Python/bytecodes.c#L336-L357) capture the loaded reference before closing the displaced one. A destructor that observes the next binding distinguishes the schedules. Preserve the exact version's instruction boundaries, release flag and unsplittable pair. Test an aliased source and destination, a displaced object's finalizer that changes the loaded binding, an unbound slot and an extended operand. Compare the actual event and ownership transcripts independently with the host. An opcode name or matching final value cannot establish equivalence.

## 2. Middle-End Invariants and Ownership Algebra

1. **Template Instantiation Firewall**: Only four value-algebra components instantiate `<T>` templates (`graph_builder`, constant/range folding with `if constexpr (std::floating_point<T>)` banning IEEE-754 reassociation, `NaN` self-equality, and `-0.0` sign erasure, Highway strip kernels dispatched once outside the strip loop via `visit_scalar_rep`, and `manifest.codec<T>()`). Dominator trees, DCE, GVN, LICM, refcount elision, cutpoint liveness, linear-scan register allocation, and `prim::resume_boxed` operate exclusively on type-erased `val<>` / `prim_node` and a 1-bit register-bank tag (`gpr` vs `fp_vec`).
2. **Two-phase `Unified64` lowering.** Keep flat tagged storage and [allocate over verified lifetimes](#registers-and-spill-slots). Compare alternatives at fixed semantics, compile budget and register pressure. Helper calls carry a compile-time `sync_mask`: `V16_SYNC_NONE` elides `step_cursor` memory stores strictly around C leaves guaranteed never to re-enter Python (`incref_pmost` and `decref_pmost` returning `0u`). Because CPython's free-threaded `_Py_DecRefShared` (`Objects/object.c:374-420`, `Python/brc.c:62-76,118-131`) can drain a detached owner thread's BRC queue and run **unrelated pending finalizers** when releasing an unmerged foreign-thread object (`ob_tid != 0 && ob_tid != _Py_ThreadId()`), `decref_pmost(obj_ref) -> uint32_t` executes **only** queue-free, non-final decrements — returning `0u` on immortals, stock GIL `ob_refcnt > 1` (`--ob_refcnt`), free-threaded owner-thread `ob_tid == _Py_ThreadId() && ob_ref_local > 1` (`--ob_ref_local`), or free-threaded already-merged `ob_tid == 0` (`_Py_REF_MERGED` CAS `shared_count > 1 -> shared_count - 1`) — and on **all other states leaves the reference count untouched and returns `1u`** in `w0`/`eax` so the caller branches (`cbnz w0` / `test eax, eax; jnz`) to a `V16_SYNC_FULL_CURSOR` `decref_cabi(obj_ref)` stub (subject to [ownership and observation checks](#ownership-across-edges) at the release). `V16_PRESERVE_MOST` is never applied to FP/SIMD helpers, and `reg_alloc.cpp` explicitly marks Clang's `preserve_most` vector clobbers (`x86_64`: all `xmm0..xmm15`; `arm64`: `v0..v7`, `v16..v31`, and upper 64 bits `v8..v15[127:64]`).
3. **Local events are uses.** The Braun-style `slot_ssa_builder` produces block arguments and per-block event slices `[ev_begin, ev_end)`. Allocate in execution order, including edge moves and recovery uses. Keep the event's source and any displaced owner live until their last required transfer. A checked load emits a distinct `#21 borrow_pin` projection and `load` event. `LOAD_FAST_AND_CLEAR` transfers the previous nullable object and unbinds its slot. A store restores unbound state for the null handle. A deletion requires a bound local. For `3.14+` fused `STORE_FAST_LOAD_FAST` keep the old reference through load capture (`LOCAL_EV_DEFER_RELEASE`). For the `3.13` pair and for `STORE_FAST_STORE_FAST` close it at the first store. Preserve both actions even when the indices coincide. Verify that early register reuse cannot change a finalizer's observations.

   Keep the verified `resume_graph` immutable. Build `opt_graph` in `compile_arena` only for selected work. Use existing source IDs to map inputs as needed. Seed demanded results, effects, guards, exit bindings, exceptional successors and loop-carried arguments. Close demands to a fixed point, including all incoming edges. A cold path can stay solely in the source graph if its whole interface is recoverable. Predeclare joins for cycles, simplify as operands become available and emit surviving computations once. Subsequent GVN, LICM, SROA, representation and strip passes operate on that projection. No mutation or alias of source storage through optimization. Fold `borrow_pin` only while retaining its ownership requirements. Preserve all [recovery bindings](#resolving-exit-operands), original effect order and [strip commits](#strip-legality-and-recovery). Never split a `LOCAL_EV_DEFER_RELEASE` pair. A moved guard needs the destination's recovery coordinates and proof that speculation is legal there.

   **Account for both graphs.** At the specified widths, `N` source nodes and `E` local events retain at least `16N + 20E` bytes before blocks, auxiliary storage, alignment and maps. A 64-node graph with one local event already exceeds 1 KiB. Projection saves only transient work. For an eager clone of `N` nodes versus `M` emitted nodes with `I` extra bytes of indices and scratch, the node-copy saving is `16(N-M) - I` before arena rounding. It can be negative on a fully selected graph. Reuse existing maps, charge all visits including abandoned work to D2, and compare measured arena high-water marks, compilation time, installed bytes and first-result time on tiny, dense, sparse and cyclic graphs. Retain the simple dense path where cheaper. Verify both against the same source graph and forced exits.

4. **Representation and identity (`rep_pair_table`).** Index the existing `rep_pair` by the original boxed definition. Several distinct objects may share a numeric SSA value after optimization. Never infer a unique object from that value. For a selection such as `min(a, b)`, keep the winning operand's handle on the same edge when identity is live. Equal values select the first argument. A store of an existing float must install that object even if the displaced float has one reference. If a computed object escapes twice, materialize it once per dynamic definition and reuse its handle. Propagate identity demand backwards from returns, stores, calls, comparisons by identity and exit maps. Pure arithmetic consumers need only the payload.
5. **Two-Tier Borrowing-Compatible Container Algebra**:
   - **Tier 1 (Comprehension deforestation)**

     An eager list completes before its consumer runs. For example, `any([1 // x for x in (1, 0)])` raises where the generator form `any(1 // x for x in (1, 0))` returns `True`. Prove that fusion preserves producer and consumer order wherever observable, including exceptions, callbacks, short-circuiting and finalization. Every exit must recover the live prefix without repeating effects. Use constant space only if the prefix is dead or recoverable from bounded state. Otherwise retain the list and its original evaluation order.
   - **Tier 2 (Homogeneous `PyList` Strip Gather)**: Under a per-strip `val<locked_tok>`, `stream_kernel` pipelines 4 loads from `PyListObject::ob_item`, batch-guards `PyLong_Type` + `lv_tag < (3u << _PyLong_NON_SIZE_BITS)` (1- and 2-limb integers `|x| < 2^60` on 30-bit digit builds, decoded branchlessly by widening 30-bit `uint32_t` digits to 64-bit first: `(ndigits == 0 ? int64_t(0) : int64_t(uint64_t(d0) | (ndigits == 2 ? (uint64_t(d1) << 30) : 0ULL)) * sign)`, UBSan/MSan-safe when `ndigits == 0`; `ndigits >= 3` stops at the exact lane) or `PyFloat_Type`, stopping at the first heterogeneous lane via `FindFirstTrue`. Check the host's digit layout and synchronization rules first. Keep CPython boxing and [list growth](https://github.com/python/cpython/blob/v3.12.10/Objects/listobject.c#L45-L91) for an escaping comprehension. Eager `PyList_New(N)` can move an allocation failure before an earlier effect and change [observable capacity](https://github.com/python/cpython/blob/v3.12.10/Objects/listobject.c#L2834-L2848). Truncating a partially filled list cannot restore those observations.
6. **Ownership and effects.** [Track references across edges](#ownership-across-edges) in dense compile-time side tables indexed by node ID (zero `std::unordered_map`). Keep the `16 B` node, three borrow kinds and existing exit ABI. [Check the resulting graph](#checking-the-result) before lowering.

### The source operation survives specialization

Keep the [registered](../../../bench/python/suites/_registry.py) name `#26 call_direct` for a source call with a candidate direct target. Its descriptor records the already evaluated callable, receiver convention, arguments, keyword names, source location, consumption and exceptional successor. The boxed graph preserves the versioned host call. The name alone never authorizes direct dispatch. Bind a direct entry only when [D3](runtime-and-deopt.md#a-direct-call-can-complete-with-an-unexpected-result) permits it. Losing the target proof cannot erase the call. Reserve `#27` for internal frame-independent leaves.

Likewise, preserve the source operator and object operands on a dynamic lookup, comparison or arithmetic operation. A generic comparison can produce an object. Its truth test is a separate operation with its own failure site. The optimized graph may use a Boolean comparison only where the demanded result permits it. Keep the source descriptor in the existing side tables. Do not reverse-engineer Python semantics from a machine predicate or invent a helper with unspecified effects. If the source action cannot be represented, decline before effects.

Where the primitive permits it, a source operation can **stay in native control flow with a generic implementation**. Use its existing versioned host action, original effect set, actual result convention and both outgoing edges. Publish observable caller state before entry and kill affected facts on return. Join compatible results through the ordinary block arguments. Invoke [D5](runtime-and-deopt.md#repeated-transitions) only where the continuation needs it. For `#26` a host result is one owned object or an active exception. On invalidation or incompatibility continue from that completed outcome. Reserve every required spill before the call. Never retry it. This option does not give `#5` a new dynamic lowering.

### Effects of one operation

Use the existing `ops.def` and the resolved descriptor of each access or call to answer one compile-time query. The substrate describes abstract resources. The lifter and host provide the versioned behavior of Python operations, helpers and local events. Keep these answers out of `prim_node`.

| Question | Consumers |
|---|---|
| Which bindings or byte ranges can this operation read, overwrite, relocate or publish? | Value numbering, forwarding, dead stores, borrow validity and strip scheduling |
| Can it raise, allocate, run Python, expose a frame, suspend protection or invalidate a dependency? | Guard placement, reference handling, call lowering and admission |
| On **each** outcome, what has been consumed, produced and committed? | Edge transfers, exit liveness and [D5 recovery](runtime-and-deopt.md#4-primresume_boxed-continuation-span_guard-raii-and-exc_range-d5) |

Derive the answers from the actual operands, helper contract and proved facts at the use. Without a verified D3 contract, `#26` can read or write any reachable state, allocate, re-enter Python, suspend protection and raise. The verifier must account for both outcomes, invalidate unprotected facts on each and reject a missing or out-of-range required cutpoint. Preserve the host call and refuse any narrower effect claim. A dispatch proof alone does not prove purity. A field offset, a successful return or a C calling convention establishes none of these permissions. Use the same query across passes. Keep [independent validation](semantic-verification.md#from-a-rule-to-a-particular-compilation) against source behavior.

**Forget a fact at the first possible interference.** Record what a cached fact depends on. Kill it on possible overlap, loss of protection or an intervening observer capable of changing it. An unknown index may overlap every element. A store can invalidate a slot while leaving a captured scalar intact. An exit can observe a store which the next native store appears to overwrite. After a poll retain an invariant scalar, discard an unprotected list address and recheck a mutable binding before reuse. [Watcher registration](runtime-and-deopt.md#when-a-dependency-starts) has a separate lifetime from a code pin.

At a join, first rename facts through the edge arguments. Keep guarantees true on **all** incoming paths and union possible effects. Loop entry facts must also survive the back edge. Conservatively drop a fact if the proof would exceed the compilation budget. A loop with no iterations cannot expose an extra lookup, exception or user callback in its preheader.

### Joining local alternatives

Specialize to the first existing successor that both paths can enter safely. Start with one operation. Emit ordinary `region_branch` tests, one additional straight-line implementation when justified, and `region_jump` with the result. The next operation has one body. A failed test may try the alternative only while all work since the shared source position is discardable. Prior committed effects stay committed. A miss of both arms takes the original exit with the evaluated operands. This local form needs only existing branches. [D5](runtime-and-deopt.md#return-to-the-same-loop) handles a miss that needs boxed execution.

For example, in `if x > t` with an exact binary64 threshold, use the [integer projection](#numeric-lowering) for an exact signed-64-bit integer and an ordered comparison for an exact float. Both arms deliver a boolean. Neither rounds a large integer to compare it. A wider integer or a subclass still reaches the original operation. A user comparison can return a non-boolean object and truth testing it can raise. Keep these events separate on that path.

A join requires the same next source operation and event, compatible stack and local bindings, handler and resource state, and a proved representation and ownership transfer for each live input. Preserve path-specific identities and values through block arguments. Distinct histories may lead to the same code. Each path must already have produced **its own** correct observable prefix. An equal machine result alone cannot license merging two continuations. If these requirements fail, keep the [original continuation](runtime-and-deopt.md#4-primresume_boxed-continuation-span_guard-raii-and-exc_range-d5).

Share identical bodies after their guards, allow at most one extra arm per selected source operation and never clone a suffix or recursively specialize an added arm. Reuse the existing exit for misses when its map agrees. Otherwise charge the distinct map and stub. Evaluate [interacting sites](observability-and-debugging.md#which-exits-can-be-avoided) together.

### Specialize loop inputs independently

Use the same incoming rule at every [selected block](runtime-and-deopt.md#return-to-a-native-block). A loop additionally has recurrence constraints. Compute the demands at a loop header by [backwards substitution](#ownership-across-edges) through its incoming edges. Include the [boxed predecessor](runtime-and-deopt.md#return-to-the-same-loop) before freezing the optimized graph. Seed it with **source** bindings at the header, including the live iterator and locals. A value computed in the old preheader may be unavailable there. For each demanded input choose an existing representation supported by every incoming transfer, possibly after a checked conversion. Merge facts only after those transfers. Drop a fact or keep its input boxed when a proof fails. Iterate to a fixed point within the existing graph budget.

* **Require facts at their first use.** A type test on the next element normally belongs after fetching it. Do not peek at it from the previous iteration or fetch it a second time. A dead numeric projection cannot make the header ineligible. A dead local can still own an object visible through the frame.
* **Keep independent work native.** In a loop that counts `x > k` and updates `s = s + x`, carrying `s` as an `obj_ref` permits a host addition while the index and comparison remain specialized. An exact integer outside signed 64-bit range can still be compared to a signed 64-bit bound by its overflow direction. [Check the error separately](https://docs.python.org/3.12/c-api/long.html#c.PyLong_AsLongLongAndOverflow) and guard exact type before conversion. A wider bound, an identity use or a subclass changes what is needed.
* **Keep the representation choice local.** Compare an unboxed recurrence with a boxed one under the same budget. For a mixed loop, carry the actual object when required and specialize its consumers separately using `rep_pair_table`. A result that fits again may be projected only where ownership and identity permit it. Neither a permanently wide value nor an unsupported host operation warrants repeated failed conversion of unrelated inputs. A host addition still pays for its call, allocation, observation and error path. It cannot be declared `call_frame_pure`.

Use one header body for the selected contract. For a dependency that survives every native back edge but can be lost during a boxed interval, place a check or reload on the **incoming cold edge**. Check the initial entry too. For example, a stable immutable threshold can be projected once per entry and reused on the native cycle. If it can be reassigned through an exposed frame, read the current binding on return. If a poll or callback on the native cycle can break the proof, it needs its own revalidation at the affected use. Never replay a lookup, acquire or allocation from the preheader to manufacture an input.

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
- On a free-threaded build, prefer the [host uniqueness check](https://docs.python.org/3.15/c-api/object.html#c.PyUnstable_Object_IsUniquelyReferenced) where supported. Use the particular build's inline predicate only with evidence of equivalence. Ownership bits alone cannot establish continued privacy. End a privacy proof before publication, re-entry or suspension. Fresh, provably private objects can skip the dynamic check. Otherwise take the real critical section.
- Track `non_null` separately. A checked local load or `box` proves it on success only. Preserve the unbound sentinel through `load_and_clear` and restoration. Require a dominating proof on every incoming path before dereferencing. A nonzero handle alone gives no lifetime guarantee.

### Resolving exit operands

Keep the original `FrameState` bindings at each `(resume_prim_pc, resume_ev_idx)`. A rewrite may redirect a payload globally only when the replacement has the required representation, is available at every affected use and preserves the source semantics there. A branch-local guard licenses substitutions only on its dominated paths. Keep the original operand elsewhere. Never redirect object identity, ownership, local events or resume coordinates by numeric equality.

For a batch of global replacements, `replace_all_uses_with` can defer updating exit operands. Initialize `next[v] = v` on demand. Record `from -> to` only for distinct current representatives. Append `from` to a retirement list and set `next[from] = to`. Never reuse a retired ID in that batch. Resolve the batch before the first pass that reads those maps, computes liveness or deletes backing definitions.

1. Visit retirements in **reverse replacement order** and set `next[v] = next[next[v]]`. A target was live at replacement time, so any retirement of that target has already been resolved. Node numbering gives no such guarantee.
2. Resolve each affected payload once. Preserve separate bindings even if they now share bits. Include the field versions at that exit. A store to one virtual field leaves its siblings intact. For acyclic virtual objects visit dependencies before parents and reuse each materialized identity. If a cycle or simultaneous loop instances cannot be reconstructed, keep the source allocations.

For `V` IDs, `R` redirects and `S` operand occurrences, this costs `O(V + R + S)` per batch including initialization, plus the cost of proving eligibility. Skip the table for an empty batch. Compare with eager updates on small graphs as well as rewrite-heavy ones. Charge the whole compilation to D2.

### Checking the result

Use the same transfer rules in the analysis and insertion steps of `materialize_ownership`. Have `verify_graph` check the **emitted** actions against successor requirements, including each back edge, exception and resolved exit map. Reject missing owners, stale borrows, unproved dereferences or a release that crosses an observable boundary. [D20](semantic-verification.md#from-a-rule-to-a-particular-compilation) checks the correspondence to the original program independently. See the [ownership witness](verification-and-benchmarks.md#14-ownership-at-a-join).

**Preserve `exit_ok`.** Track `has_side_effect` monotonically and propagate `has_prior_effect` by OR at merges. The bit can forbid restart. Its absence cannot prove that the [prefix can be discarded](runtime-and-deopt.md#one-activation-per-invocation). After a memory, container, attribute or local-slot write, no guard or checked operation may resume before that write or split a fused pair. Encode all live values in the compact varint `slot_map`. Reject frameless `MAY_RUN_PY` after effects. This includes a `release_ref` or replacement in `DICT_INLINE_VAL`, `T_OBJECT_EX` `SLOT_MEMBER` or `LIST_ELEM` unless the displaced value is null or a proven queue-free, container-free atomic leaf (`None`, `bool`, exact `int`, `float`, `str` or `bytes`). For non-null values on free-threaded builds also require immortality, current-thread ownership or a merged state (`_Py_IsImmortal(v) || v->ob_tid == _Py_ThreadId() || v->ob_tid == 0`) under the [decrement contract](#2-middle-end-invariants-and-ownership-algebra). Establish the proof by SSA provenance or a pre-effect slot guard with no intervening suspension or aliasing write.

### Registers and spill slots

The [allocator](../../../cpp/src/substrate/reg_alloc.cpp) already computes block liveness, prioritizes values by weighted uses, tries coalescing and rematerialization, and revisits spills. Keep one location per virtual register and one backwards analysis. Account for each actual read, write and clobber, including parameter moves, edge copies, calls, cold stubs, reconstruction inputs and values used only to unwind. The hot weight of a cold use can be zero. Its lifetime cannot be dropped.

**Pack existing spills.** Exclude rematerialized values, address-taken storage, call saves, outgoing arguments and scratch. For interchangeable aligned eight-byte spills, take each conservative closed interval from the first required write to the last possible access, extended over live edges. Sort by start and reuse a slot only if its previous end is **strictly earlier**. Early uses and late definitions may have distinct events only when emission actually reads before writing. Parallel copies remain simultaneous.

For `s` such intervals a minimum-end heap costs `O(s log s)` time and `O(s)` scratch. Whenever a new slot is needed, every earlier slot contains an interval live at the new start. Their simultaneous occupancy is a matching lower bound. This minimizes slots for those fixed intervals. It says nothing about optimal register choice, nonconvex storage lifetimes, alignment padding or execution time.

**Consume a spill at its use on SysV x86-64.** For [`BranchCmpI64`](../../../cpp/src/substrate/emit_x86_64.cpp) require a register left operand and a right operand with [`vi.spilled && !plan.is_remat(v)`](https://github.com/Yikai-Liao/v16/blob/e2343cbc40a13ee2544f18f867a128b70a7bec10/cpp/src/substrate/emit_x86_64.cpp#L212-L218). Prove the right slot initialized on every incoming edge and still live at the comparison. A rematerialized value can have no stored copy. Then try `cmpq disp(%rbp), %reg` followed by the same condition branch. Replace the reload and compare, preserving operand order, width and flags. This removes a temporary and an instruction. The memory read remains. Use the same emitter and keep the explicit reload for illegal addressing or two memory operands. Do not extend this rule to an earlier source load without proving its precise effect position and all recovery uses, as in [Cranelift's sinking checks](https://github.com/bytecodealliance/wasmtime/blob/8a7f63f70e1290aac3bf7d594a77529f490565ad/cranelift/codegen/src/machinst/lower.rs#L1604-L1681).

**Defer finer liveness until the remaining spills justify it.** First pack existing spills and evaluate the memory operand below. Recheck pressure on selected code with all recovery uses included. Only consider block-local rescue if measured hot spills still stem from false conflicts. The current minimum and maximum event numbers cover blocks where a value is dead. Borrow [regalloc2's disjoint ranges](https://www.cfallin.org/blog/2022/06/09/cranelift-regalloc2/). In the existing rescue pass, try a register rejected only by that envelope. Aggregate occupied blocks per physical register, including previous rescues, fixed uses and clobbers. Disjoint masks suffice for the block test. For intersecting masks initially retain the conservative assignment. Any later refinement must prove disjoint local intervals against every occupant, extending to the block boundary when live in or out. Keep fixed-register, scratch, bank, alias and call constraints. Bound recorded ranges and comparisons in the arena. An exhausted trial retains the conservative allocation. Invalid liveness or arena failure rejects compilation.

For example, entry defines `a` and branches to either a fallthrough block computing and returning `b`, or a later block returning `a`. The envelope of `a` covers `b`. No execution needs both there, so they can share a register without an edge move. Add a single exit from the fallthrough that needs `a` while `b` is live and sharing must fail. A layout change cannot supply that proof.

Validate actual location contents on all successors after moves and final layout under [D20](semantic-verification.md#from-a-rule-to-a-particular-compilation). Include same-event overlap, a loop-carried value, a call clobber, an exit-only use, swapped signed and unsigned comparisons, a rematerialized constant with no slot, and a stale slot map as controls. Compare each change separately on equal work. Record compile cost, arena peak, spills, actual reloads and stores, aligned frame bytes, linked bytes and paired runtime. Keep the simpler path when savings do not pay for the extra analysis.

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

**Establish a valid view first.** For #30–32, [the host buffer contract](https://docs.python.org/3.12/c-api/buffer.html) owns acquisition, release, errors, format, byte order and indexing. Acquiring an extra export can invoke an extension or prevent resize. Prove it unobservable or use the source operation. On partial failure release only successful acquisitions, once, in the required order. A read-only view can have writable aliases. Neither an export nor a large trip count authorizes dropping the GIL, concurrent raw access, coalescing stores, or moving a poll. Require a stable lifetime and an actual exclusion or immutability proof for the proposed interval, including free-threaded builds.

For direct 1D views check the access type, conversion and writability, shape, item size and reachable addresses with checked arithmetic. `len` is a logical byte count. Pointer-indirect `suboffsets`, unproved extents, incompatible formats, unsupported memory effects and unproved alias relationships stay with the host. Different virtual addresses alone cannot exclude aliases of shared backing storage. Never dereference an empty view. Only after these checks use the [existing classifier](../../../cpp/src/substrate/tile_kernels.cpp) for contiguous, exact in-place, splat or checked positive-stride gather candidates. For legal direct views that lack a vector schedule use scalar source order with alignment-safe accesses. A scalar route still needs a complete validity proof.

**Prove independence from the storage contract.** For each pair containing a write, compare the bytes the two operations can actually touch. Two live allocations with independent storage suffice. For views of the same backing store use disjoint byte offsets in a common coordinate system. Alternatively, if either side has a stable mapping where every access to the same mutable byte must use the same virtual address, disjoint checked address ranges suffice. An alias would require a common address, contradicting disjointness. This is a sufficient test. Strided views can be disjoint even when their bounding intervals overlap.

A fresh private destination with that guarantee can qualify against an existing source. Carry the proof from the allocation or exporter through the validated view for this interval. An exact container type, a different owner, `OWNDATA` or the current allocator alone cannot establish it. [Python allocators](https://docs.python.org/3.12/c-api/memory.html#c.PyMem_SetAllocator) and [per-array allocation handlers](https://numpy.org/doc/stable/reference/c-api/data_memory.html) can differ. Two mappings of the same writable file may have disjoint addresses and overlapping bytes. Invalidate the proof on relocation or lost protection. No page inspection, extra export or new IR operation is required. Independence clears only the alias check.

**Prove a range once.** For a stable affine index `a*i+b` over a nonempty run, its extrema are at the endpoints. Use widened or checked arithmetic including byte scaling and the last byte. Intersect valid runs for all streams with the next required poll. This can discharge all interior bounds checks with two endpoint tests per stream. A failed test selects ordinary ordered execution, never an early exception. Preserve negative-index normalization and the first actual fault. After invalidation or a callback reestablish all affected premises.

**Bound the number of outstanding reads.** Borrow [LLVM's dependence-distance test](https://llvm.org/doxygen/LoopAccessAnalysis_8cpp_source.html#l03298) for one forward element map, `dst[i] = f(src[i])`. Assume equal-width aligned unit strides, a known common allocation, one read then one write per iteration and no other effects or observers. Let `d` be the signed destination offset from source in elements. A group reads all `g` inputs, then writes its outputs before any next-group read.

An earlier write `i` must reach read `j` precisely when `j = i+d` with `j > i`. Such a pair exists inside the group exactly when `0 < d < g`. In that case a snapshot of the inputs can be stale. For `d <= 0` the required reads precede the overwrites. For `d >= g` every required earlier write is already complete. Induction over groups preserves each read and final storage. This proves memory order only. Apply the arithmetic and failure rules separately.

Keep `classify_stream_views` conservative for unqualified callers. A kernel with a complete proof can refine a shifted verdict from the original validated views, independent of partial classifier flags. Use the largest **actual** read group, including unrolling and software pipelining. At `d = 4`, four binary64 lanes on AVX2 can work while reading two such vectors ahead can fail. Cap the schedule at a supported safe width or keep scalar order. Require an alias-permitting kernel and check the final load/store order. A `restrict` destination disqualifies overlapping inputs. Report the chosen contiguous route as `FULL_SIMD` with the distance and group in the offline audit. Reserve `INPLACE_SIMD` for exact alias. All other overlap needs a separate proof.

`span_acquire` classifies addresses. `stream_kernel` must also prove that the chosen load/store schedule preserves data dependencies and the first observable failure in scalar order. Even identical in-place views can read a value written earlier in the same iteration. Forward that value or keep scalar order. Exclude operations that could expose speculative stores or faults from later lanes.

For a strip starting at global index `base`, let `lane` be the first failing lane. The prefix transaction may commit the preceding `lane` iterations and their accumulator state, then resume at `bb_scalar_hdr(base + lane)`, **only if the failing iteration has committed no effects and has no pending error**. A source store before a failed division guard can be deferred to this scalar retry only if it has not been published and all dependencies on it were preserved. Once published, the exit needs the precise post-store `(resume_prim_pc, resume_ev_idx, slot_map)`. A header restart would repeat the store.

**Resume vector work after a miss.** For a fixed, legal contiguous stream, partition the original range into groups of `W` active lanes and a tail. Commit the proved prefix of a failing group. Finish the faulting action in source order, then use the native scalar body for the group's remaining eligible elements. Re-enter the vector body at the next original group boundary after [D5 validation](runtime-and-deopt.md#return-to-the-same-loop). Reload all uncommitted inputs. Never reuse speculative lanes after a callback. Derive the boundary from the committed index and original stream origin. Preserve the scalar tail and poll schedule.

For `N` elements and `F` declined lanes, if the schedule, width, legal access and continuation stay valid, each full group is tested at most once. At most `(W - 1) * F + N % W` otherwise eligible elements need scalar handling. Each affected full group charges at most `W - 1` such elements to its first miss. Count vector attempts, committed vector lanes, scalar work and host actions separately. Use the existing Highway kernel and scalar body. A changed export, alias relation or iteration order requires fresh admission.

If that proof fails, choose scalar code before the strip. If scalar code also lacks a valid continuation, reject native entry. Apply the same rule to lists and buffers.

## 3. Six-Category 32 Untyped Orthogonal Primitives (`cpp/include/substrate/prim/ops.def`)

The 32 primitives serve simultaneously as the **Unified64 lowering IR** and the **`prim::resume_boxed` execution semantics**:

| # | `prim_op` | C++20 Typed Builder Signature | Middle-End Rewrite & `resume_boxed` Contract | Native Lowering Contract |
| :- | :--- | :--- | :--- | :--- |
| 1 | `constant` | `constant<T>(v) -> val<T>` | Const-pool dedup; immortal `obj_ref` constants bypass RC | Immediate or PC-relative load |
| 2 | `unary` | `unary<T>(kind, val<T>, policy) -> val<T>` | `neg, bit_not, abs, sqrt`; signed `neg` catches `INT64_MIN` -> `cutpoint_id` | Single instruction (+ `b.vs` / `jo`) |
| 3 | `binary` | `binary<T>(kind, val<T>, val<T>, policy) -> val<T>` | `add, sub, mul, div_ieee, bit_and, bit_or, bit_xor, shl, shr` under [numeric lowering](#numeric-lowering). Use `wrap` only with the required range proof | Integer ALU / `adds+b.vs`; float `fadd/fsub/fmul/fdiv` |
| 4 | `divmod_floor` | `divmod_floor<T>(kind, val<T>, val<T>, cutpoint_id) -> val<T>` | Python floor `//` and divisor-signed `%`; **integer `rhs == 0` and float `rhs == ±0.0` (`Objects/floatobject.c:587-679`) branch to `cutpoint_id` to raise `ZeroDivisionError`, while integer `INT64_MIN // -1` branches to `cutpoint_id` for arbitrary-precision `PyLong` overflow continuation (`2**63`, remainder `0`)**; nonzero float uses `_float_div_mod` (`1.0 // 0.1 == 9.0`, `-0.0` sign preserved) | Branchless sign-adjusted integer div; `fcmp/ucomisd ±0.0 -> cutpoint_id` + `noexcept` `_float_div_mod` leaf |
| 5 | `compare` | `compare<R>(pred, lhs, rhs) -> val<R>` | Keep [object results](#the-source-operation-survives-specialization) until proved Boolean. Use `val<bool>` for signed, unsigned and IEEE-754 predicates after [mixed operand legalization](#numeric-lowering) | Fuse proved predicates with a branch. Keep dynamic comparisons in D5 |
| 6 | `select` | `select<T>(val<bool>, val<T>, val<T>) -> val<T>` | Pure ternary select; constant condition or identical arms fold | `csel / fcsel` (`cmovcc / blendv`) |
| 7 | `cast` | `cast<To, From>(kind, val<From>, cutpoint_id) -> val<To>` | Four disjoint subops: ① `widen_exact` (**strictly lossless injections only**: `bool/i8..i32 -> i64/f64`, `u8..u32 -> i64/u64/f64`, `i8..u64 -> exact_acc`, `f32 -> f64`); ② `int_to_float_ieee` (`i64/u64 -> f64/f32` per `Objects/longobject.c:3567`); ③ `narrow_checked` (bounds, `i64<->u64` sign/MSB, `exact_acc` 512-bit carry, or a [host-specific narrowing failure](#preserve-the-operations-rounding-points) -> `cutpoint_id`); ④ `bitcast` | Zero/sign extend, `scvtf/ucvtf`, range and carry guards |
| 8 | `unbox` | `unbox<T>(val<obj_ref>, cutpoint_id) -> val<T>` | Pure scalar read; binds `rep_pair_table`; type mismatch or multi-word `PyLong` > `int64` -> `cutpoint_id` | Position-independent ALU decode from `int_layout_desc` / `field_desc` (zero object-code scraping) |
| 9 | `box` | `box<T>(val<T>) -> val<obj_ref>` | Lazy boxing sunk to true escape edges or cutpoints; reuses the original definition's dominated `rep_pair_table` handle | Calls `box_fn` (`OOM` returns `0` -> exception unwind) |
| 10 | `depend_watch` | `depend_watch(watch_tok) -> void` | Compile-time dependency [from enrollment through use](runtime-and-deopt.md#when-a-dependency-starts). Separate guards cover uncovered intervals | **0 hot instructions** |
| 11 | `guard_pred` | `guard_pred(val<bool>, cutpoint_id) -> void` | Predicate guard (type, flags, validity, bounds). Reuse only if the fact and failure position remain valid | `cmp/tst/cbz + b.cc cold_stub` |
| 12 | `guard_epoch` | `guard_epoch(base, desc_id, exp, cutpoint_id) -> void` | Validate the specific fact covered by a live version. A [keys version](runtime-and-deopt.md#cache-only-what-is-stable) cannot guard a value. Hoist only across proved stability | Sized load (`acquire` if needed) `+ cmp + b.ne` |
| 13 | `load_field` | `load_field<T>(base, desc_id, mem_opts) -> val<T>` | Alias-isolated (`OBJ_TYPE, SLOT_MEMBER, DICT_INLINE_VAL`); `3.13t+` `VOLATILE` requires `val<locked_tok>` (`Py_NewRef`) or `_Py_TryIncrefCompare` with locked `Py_NewRef` fallback | Inline offset load (`ldar` on ARM64 `ACQUIRE`) or `pmost` helper |
| 14 | `store_field` | `store_field<T>(base, desc_id, val<T>, mem_opts)` | Forward or remove only under the [effect proof](#effects-of-one-operation), including observers and displaced owners. `VOLATILE` requires `val<locked_tok>` | Sized store (`stlr` on ARM64 `RELEASE`) |
| 15 | `load_indexed` | `load_indexed<T>(base, idx, desc_id, mem_opts) -> val<T>` | Isolates `TUPLE_ELEM, LIST_ELEM, RAW_BUFFER`; `3.13t+` `LIST_ELEM` requires `val<locked_tok>` and [protects surviving elements](#ownership-across-edges) before invalidation | Scaled indexed load |
| 16 | `store_indexed` | `store_indexed<T>(base, idx, desc_id, val<T>, mem_opts)` | Preserve unrelated facts only when slot replacement, release and callbacks cannot affect them | Scaled indexed store |
| 17 | `alloc_virt` | `alloc_virt(shape_id, slots) -> val<obj_ref>` | Allocates non-escaping aggregate with unique `virt_obj_id`; SROA promotes fields to registers | Elide only with proof of unobservable allocation, failure and lifetime |
| 18 | `commit_virt` | `commit_virt(vref, ctor_id, fields) -> val<obj_ref>` | Materializes host object at escape edge and rebinds downstream cutpoint references to `virt_obj_id` (**preserves `a is b`**) | Host constructor + inline slot writes |
| 19 | `retain_ref` | `retain_ref(val<obj_ref>) -> val<obj_ref>` | Refcount `+1` for an owning destination. Elide only under the [edge and observation rules](#ownership-across-edges) | GIL non-debug: 3-instruction inline offset sequence; `3.13t+` / `Py_DEBUG`: `incref_pmost` |
| 20 | `release_ref` | `release_ref(val<obj_ref>) -> void` | Refcount `-1` on proven queue-free atomic-leaf `obj_ref` (or pre-`has_side_effect` guarded value); `decref_pmost` completes alive non-BRC decrements (`0u`, `V16_SYNC_NONE`) and returns `1u` untouched on `rc == 1` or unmerged cross-thread states, branching to `V16_SYNC_FULL_CURSOR` `decref_cabi` | GIL non-debug: inline `rc > 1` dec + cold `cabi` `decref_cabi`; `3.13t+` / `Py_DEBUG`: `decref_pmost` + `cbnz w0` / `jnz` cold `decref_cabi` |
| 21 | `borrow_pin` | `borrow_pin(v, owner) -> val<obj_ref>` | Keeps the [anchor](#ownership-across-edges) live through uninterrupted use. Invalidate the borrow on loss of its binding or protection | **0 machine instructions** |
| 22 | `critical_enter` | `critical_enter(a, opt_b, slot) -> val<locked_tok>` | Single/dual `PyCriticalSection` or [proved exclusive access](#ownership-across-edges). Both end at `MAY_SUSPEND_CS` | Set `cs_active[slot]` when actually acquired. Elide only while protected by privacy or the GIL |
| 23 | `critical_exit` | `critical_exit(val<locked_tok>) -> void` | Closes `val<locked_tok>`; Verifier enforces 1-to-1 pairing | `exit1/2` on `3.13t+`; **0 instructions** on GIL |
| 24 | `region_branch` | `region_branch(val<bool>, t_bb, f_bb, t_args, f_args)` | Block-argument conditional branch (replaces fragile Phi nodes) | Conditional branch + parallel edge moves |
| 25 | `region_jump` | `region_jump(target_bb, args)` | Unconditional jump and loop backedge join | Direct branch or fallthrough |
| 26 | `call_direct` | `call_direct<T>(desc, args) -> val<T>` | Preserve the [source call](#the-source-operation-survives-specialization). For direct dispatch bind the [D3 entry and results](runtime-and-deopt.md#a-direct-call-can-complete-with-an-unexpected-result). Only `OK` defines the specialized result. Use distinct cold edges for a miss, error or completed boxed result | Guarded direct call, replaceable slot, [generic host action](#the-source-operation-survives-specialization) with normal and exceptional edges, or D5 at the pending operation |
| 27 | `call_frame_pure` | `call_frame_pure<T>(fn, eff, args, cutpoint_id) -> val<T>` | **Restricted to `noexcept` frame-independent internal / `libm` / Tessera C leaves**; `c_profilefunc` or `C_CALL` routes whole call to `interp_vectorcall` | Standard C ABI call |
| 28 | `safepoint_poll` | `safepoint_poll(cutpoint_id) -> void` | Take the cold edge on `eval_breaker != clean_eval_breaker` (`3.12` quantum/signal check) **or** armed local monitoring; clears `locked_scope` borrows; after `_Py_HandlePending`, re-checks observation AND `!unit->detached && unit->expected_dep_epoch == meta->dep_epoch` | 2–4 instructions on backedge |
| 29 | `deopt_continue` | `deopt_continue(cutpoint_id, fault) -> !` | Ends this path at its exact [D5 state](runtime-and-deopt.md#transfer-and-ownership). Only a separate, predeclared [block edge](runtime-and-deopt.md#return-to-a-native-block) can resume native execution | [Cold stub and shared spill](runtime-and-deopt.md#3-2-mib-code_slab-layout-8-b11-b-exit-stubs-and-tbz-relaxation-d4) |
| 30 | `span_acquire` | `span_acquire(owner, spec, cutpoint_id) -> val<span_view>` | Acquires 1D PEP 3118 buffer into `streams[k]` (`k < 4`), verifies `format`/`itemsize == elem_size`, output `!READONLY`, and equal `elem_count`, and classifies pairwise address overlap across every `(write_stream, other_stream)` pair via signed `[min_addr, max_addr + elem_size)` disjointness or exact same-base unit-stride equal-width in-place aliasing | `PyObject_GetBuffer` + `ndim`/format/writability, signed-interval disjointness, and same-width in-place check |
| 31 | `span_release` | `span_release(val<span_view>) -> void` | Releases `Py_buffer` and clears `active_span_mask` bit (deopt transfers remaining bits to `span_guard`) | `PyBuffer_Release(&buf_slot)` |
| 32 | `stream_kernel` | `stream_kernel<T>(dag_id, ins, out) -> val<T>` | Require [valid access, a legal schedule and precise recovery](#strip-legality-and-recovery). Preserve the operation's floating-point semantics, including narrowing and reduction order | Highway contiguous or `GatherIndex` kernel, legal scalar `bb_scalar_hdr`, or original host action. Use `FindFirstTrue` and prefix stores only for proved transactions |

## 4. Dual-Language Standard-Layout Binary ABI (`cpp/include/substrate/abi.hpp`)

[`abi.hpp`](../../../cpp/include/substrate/abi.hpp) owns the C layout, tags, function types and C++ aliases. Use it directly for the implemented contract. **Proposed change against internal ABI 1901** for [completed calls](runtime-and-deopt.md#a-direct-call-can-complete-with-an-unexpected-result) and [diagnostic widths](observability-and-debugging.md#1-zero-leak-diagnostics-abi-cppincludesubstratedebughpp-d8-d12-d13) follows. CPython's ABI and the call protocol used by extensions stay unchanged.

```diff
--- a/cpp/include/substrate/abi.hpp
+++ b/cpp/include/substrate/abi.hpp
@@ -25 +25 @@
-#define V16_ABI_VERSION UINT32_C(1901)
+#define V16_ABI_VERSION UINT32_C(1902)
@@ -35 +35,2 @@
-    V16_STATUS_SUSPENDED = 3u
+    V16_STATUS_SUSPENDED = 3u,
+    V16_STATUS_BOXED     = 4u
```

Apply both header changes together, rebuild callers and callees, and update the [C11 layout check](../../../cpp/tests/test_abi_c11.c) and its C++ counterpart. Reject incompatible generated entries and metadata before use. Keep the existing exit, cursor, fault and synchronization codes. `V16_STATUS_SUSPENDED` remains reserved on synchronous calls. Retire these deltas when the declarations land.

* The [host manifest](../../../cpp/src/v16/runtime/manifest.hpp) resolves integer layout, reference handling and exception ranges. Require the actual build's validated layout before emitting a raw access. Route a nonzero `decref_pmost` result through the synchronized path with the original reference still intact.
* `sig_key` filters candidates. [D3](runtime-and-deopt.md#22-sharded-fn_meta-immutable-dep_snapshot-4-slot-sig_table-and-tuple_ret_abi) checks the complete convention. [D4](runtime-and-deopt.md#3-2-mib-code_slab-layout-8-b11-b-exit-stubs-and-tbz-relaxation-d4) checks all narrowing, spill and mask constraints.
* `cutpoint_desc` identifies the original byte offset, first uncommitted event and map. [D5](runtime-and-deopt.md#4-primresume_boxed-continuation-span_guard-raii-and-exc_range-d5) defines the half-open exception ranges, ownership of live resources and one materialization per virtual identity. [D7](#strip-legality-and-recovery) defines the committed prefix independently of SIMD width.
