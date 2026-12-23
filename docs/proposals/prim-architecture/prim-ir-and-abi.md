# PrimIR and ABI contract

This file is the machine readable contract for `bench/tools/audit_conformance.py`. It defines 32 untyped operations and 16 value representations. The substrate remains language neutral: CPython knowledge belongs in `cpp/src/v16`, and unsupported source operations stay on the stock interpreter path.

## Compute and proof boundary

The `leanker_v16_compute_prove` contract separates execution from proof admission.
The compute zone in `v16::prim` supports IEEE-754 `f32` and `f64`, boxed
`obj_ref` values, and `any_rep` as an erased IR view of typed values. Erasure
preserves representation tags and unboxed-versus-boxed distinctions.

The leanker specification zone uses Zero-`Any` nominal carriers, exact
`leanker.Rat` rational values, and a float-free deterministic Python surface.
A rational carrier does not by itself model IEEE-754 rounding, NaNs, infinities,
or signed zero. Verification conditions must be extracted from production
PrimIR and host AST semantics without hand-maintained shadow models.

Declarations enter the minimalist kernel through `add_decl_checked`.
Guard elision requires admitted preconditions and an audited `ClaimSet` with
pinned inductives, tied to the relevant graph, dependencies, and recovery edges.
An exported graph or a passing host witness alone grants no guard-elision
authority. Unsupported or unproved obligations retain runtime guards and the
CPython fallback. Changes to leanker's deterministic AST grammar or nominal
carrier layout, free-threaded FFI refcount or epoch assumptions, and introduction
of shadow models require a contract decision gate.

### PrimIR export

`v16.debug.dry_run` exposes optimized PrimIR through the legacy `flat_ssa` key.
Its current rows contain a graph-local integer `id` and an `op` name from the
32-operation table below. This is an operation inventory projection, and does
not yet export `rep` or full operands. Consumers must obtain representation
semantics from the 16-value `val_rep` inventory and the production graph.
Any representation-bearing export must use that inventory. The projection is
insufficient on its own for proof admission or guard removal.

## Value representations

```cpp
enum class val_rep : uint8_t {
    void_ = 0, bool_ = 1, i8 = 2, u8 = 3, i16 = 4, u16 = 5,
    i32 = 6, u32 = 7, i64 = 8, u64 = 9, f32 = 10, f64 = 11,
    obj_ref = 12, exact_acc = 13, span_view = 14, locked_tok = 15,
};
```

`val<T>` is a typed view over a representation tagged value. Graph passes, ownership analysis, deoptimization, and register allocation operate on erased values plus the integer or floating register bank. Only scalar algebra, constants, Highway kernels, and ABI codecs instantiate value templates.

## Operation table

The numeric code is the encoded operation value. `term` marks a control terminator and `effect` marks the default effect boundary. The authoritative declarations are in [`ops.def`](../../../cpp/include/substrate/prim/ops.def).

| 0 | `constant` | value | 0 | 0 |
| 1 | `unary` | value | 0 | 0 |
| 2 | `binary` | value | 0 | 0 |
| 3 | `divmod_floor` | value | 0 | 0 |
| 4 | `compare` | value | 0 | 0 |
| 5 | `select` | value | 0 | 0 |
| 6 | `cast` | value | 0 | 0 |
| 7 | `unbox` | value | 0 | 0 |
| 8 | `box` | value | 0 | 0 |
| 9 | `depend_watch` | guard | 0 | 0 |
| 10 | `guard_pred` | guard | 0 | 0 |
| 11 | `guard_epoch` | guard | 0 | 0 |
| 12 | `load_field` | memory | 0 | 0 |
| 13 | `store_field` | memory | 0 | 1 |
| 14 | `load_indexed` | memory | 0 | 0 |
| 15 | `store_indexed` | memory | 0 | 1 |
| 16 | `alloc_virt` | memory | 0 | 0 |
| 17 | `commit_virt` | memory | 0 | 1 |
| 18 | `retain_ref` | ownership | 0 | 1 |
| 19 | `release_ref` | ownership | 0 | 1 |
| 20 | `borrow_pin` | ownership | 0 | 0 |
| 21 | `critical_enter` | ownership | 0 | 1 |
| 22 | `critical_exit` | ownership | 0 | 1 |
| 23 | `region_branch` | control | 1 | 0 |
| 24 | `region_jump` | control | 1 | 0 |
| 25 | `call_direct` | control | 0 | 1 |
| 26 | `call_frame_pure` | control | 0 | 0 |
| 27 | `safepoint_poll` | control | 0 | 0 |
| 28 | `deopt_continue` | control | 1 | 0 |
| 29 | `span_acquire` | stream | 0 | 1 |
| 30 | `span_release` | stream | 0 | 1 |
| 31 | `stream_kernel` | stream | 0 | 1 |

## Core invariants

- Every node validates operation, representation, operand IDs, arity, effects, and successor bounds before lowering.
- SSA joins validate stack height and local representation on every incoming edge. A zero payload remains distinct from an unbound local.
- A representation change is emitted at the selected edge and keeps the source operation and recovery edge available until the transformation is proven safe.
- Ownership is tracked per edge and per destination. Borrowed values retain an explicit anchor; critical section suspension ends raw pointer borrows.
- Checked arithmetic, mixed integer and float comparisons, allocation, callbacks, and watcher failures preserve a CPython recovery edge.
- The source graph is immutable after lifting. Optimized graphs are projections and retain exit bindings, event order, and ownership requirements.

## ABI and fallback

The public ABI is the existing C++ standard layout in `cpp/include/substrate/abi.hpp` and the CPython vectorcall boundary in `cpp/src/v16`. Native calls use CPython's published vectorcall conventions and never change object layout or extension wheel ABI. A unit is installed only after verification and watcher registration. Any unsupported opcode, failed guard, invalidated dependency, exception, or ABI mismatch returns to the original interpreter entry with its original observable order.

The conformance audit checks the operation and representation inventories above plus the live obligation map in `bench/python/suites/_registry.py`. It does not credit disabled slices: `ENABLED_PRIM_SLICES` is the source of truth for runtime coverage.
