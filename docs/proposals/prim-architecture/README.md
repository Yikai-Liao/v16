# V16 Unified `v16::prim` Architecture Proposal

This directory specifies the holistic target architecture for V16 across stock `CPython 3.12 ~ 3.17+` and free-threaded `3.13t ~ 3.16t` (`arm64` and `x86_64`). It converges the C++20 untyped 32-primitive SSA middle-end (`v16::prim`), `1280 B` `step_cursor` strip-transaction SIMD, single-pass `prim::resume_boxed` deoptimization, zero-tax observability, formal weak-memory verification, and Foundry dual-ABI continuous performance monitoring inside an **`~8,000–8,800` AST Core SLOC** budget (down from `21,427` AST Core SLOC at `ff7c82a`).

## Proposal Map (Single Owner per Fact)

| Document | Scope and Decisions Owned |
|---|---|
| [README.md](README.md) | Architectural overview, D1–D19 decision index, First-Principles Naming Charter, hierarchical `include/` & `src/` layout, and Core SLOC budget |
| [prim-ir-and-abi.md](prim-ir-and-abi.md) | **D1, D6, D7**: `v16::prim` 32 untyped primitives, 16 `val_rep` tags, Template Instantiation Firewall, `slot_ssa_builder`, `rep_pair_table`, two-tier container algebra, `borrow_kind` ownership pass, and `<substrate/abi.hpp>` |
| [runtime-and-deopt.md](runtime-and-deopt.md) | **D2, D3, D4, D5**: Synchronous single-pass compilation, passive warmup, 16-shard `fn_meta`, `dep_snapshot` `pinned_consts[]`, 4-slot `sig_table` + `tuple_ret_abi`, 2 MiB `code_slab` 8B/11B cold stubs, `prim::resume_boxed`, `exc_range`, and `cpython_core_island.cpp` |
| [observability-and-debugging.md](observability-and-debugging.md) | **D8–D13**: `<substrate/debug.hpp>` (~90 Core SLOC), 8B signed `prim_loc`/`pc_loc`, 48B per-slab single FDE, append-only `sym_arena` `sym_record` table, `v16` & `v16.debug` Python/CLI/LLDB interfaces, mid-loop stepping, and tail-amplification attribution |
| [verification-and-benchmarks.md](verification-and-benchmarks.md) | **D14–D19**: 4-layer race & deopt verification (Relacy/CDSChecker, `verify_graph`, `3.15t + TSan + Py_DEBUG` with `V16_RACE_PAUSE` & `quarantine_poison`, `force_cutpoint_sweep`) and Foundry dual-ABI 65-mechanism / 165-case benchmark gate |

## First-Principles Naming Charter

Every C++20 and Python identifier in V16 obeys six lexical invariants:

1. **Three Orthogonal Namespaces, Zero Prefix Stutter**: Physical boundaries in [`policy.toml`](../../../policy.toml) map 1-to-1 onto `v16::prim` (language- and ISA-neutral SSA primitives, ownership passes, graph verifier, and boxed stepper), `v16::substrate` (`Unified64` machine IR, register allocator, dual-ISA emitters, 2 MiB `code_slab` / `code_pool`, Highway strip kernels, and `sym_record` table), and `v16::py` (the sole `<Python.h>` layer, including `v16::py::island` in `cpython_core_island.cpp`). C++ symbols never repeat `v16_` or `V16`; dual-language POD headers expose `v16_*` layout names to C11 and alias them prefix-free into C++ namespaces under `#ifdef __cplusplus`.
2. **Uniform Case Grammar**: All C++20 namespaces, classes, structs, unions, enums, concepts, functions, methods, fields, and local variables use STL `snake_case` (zero `PascalCase` structs, zero Hungarian `A*` prefixes). Compile-time constants, macros, and bitflags use `UPPER_CASE` (zero `kCamelCase` mixing). Template type parameters use `T`, `To`, `From`, `Fn`. Python modules follow PEP 8 (`snake_case` functions/variables, `PascalCase` session classes, `kebab-case` CLI subcommands).
3. **Canonical Stem Law (Consistent Abbreviation)**: When a domain stem is abbreviated, every identifier in the repository uses that exact stem without mixing abbreviated and spelled-out forms:
   - **Value** -> `val` (`val<T>`, `val_rep`, `val_slot`, `scalar_val`, `prim_val`; never `value`)
   - **Object & Virtual Aggregate** -> `obj` + `virt` (`obj_ref`, `alloc_virt`, `commit_virt`, `virt_obj_id`, `virt_obj_plan`; never `object`, `opaque_ref`, or `virtual`)
   - **Function & Calling Convention** -> `fn` + `pmost` / `cabi` (`fn_meta`, `pmost_unary_fn`, `cabi_unary_fn`, `incref_pmost`, `incref_cabi`, `tls_suppress_fn_watcher`; never mix `func` and `fn`)
   - **Descriptor / Location / Exception / Signature / Symbol / Dependency** -> `desc` (`field_desc`, `cutpoint_desc`), `loc` (`prim_loc`, `pc_loc`), `exc` (`exc_range`, `exc_val_slot`), `sig` (`sig_key`, `sig_table`), `sym` (`sym_record`, `copy_sym_records`), `dep` (`dep_epoch`, `dep_snapshot`)
   - **Index / Offset / Count / Epoch / Cutpoint** -> `idx`, `offset`, `count`, `epoch` (never `dep_gen`), and `cutpoint` (spelled uniformly to avoid colliding with `copy`).
4. **Ban on Meaningless `fast` Modifiers**: Never prefix or suffix any identifier with `fast` / `Fast` / `slow` / `opt`. Distinguishing names state the actual calling convention, layout, or precondition (e.g., `incref_pmost` vs `incref_cabi`, `interp_vectorcall` vs `warming_vectorcall` vs `jit_vectorcall`).
5. **Zero Homonym Collision (`box` vs `compiled_unit`)**: `box`, `unbox`, and `resume_boxed` refer exclusively to scalar <-> `PyObject*` representation conversion. Immutable native code artifacts are named `compiled_unit` (`active_unit`, `UNIT_FRAME_OFFSET`, `pin_count`, `pinned_consts[]`, `pinned_callees[]`, `unit_allocs == unit_reclaims + live_units`).
6. **Self-Evident State Predicates, Zero Paper Acronyms**: Replace external nicknames and metaphors with direct structural names (`sig_table` instead of `CLSV`, `dep_snapshot` instead of `Preloader`, `widened_cutpoint_mask` instead of `blown_fuse_mask`, `borrow_kind` instead of `BorrowSupport`, `has_side_effect` instead of `ext_mutated`, `clean_eval_breaker` instead of `quiescent_breaker`, and `tls_suppress_fn_watcher` instead of `tls_in_tb_synth`).

## Hierarchical `include/` and `src/` Directory Architecture

Public headers under `cpp/include/` expose only thin cross-layer contracts (zero `<Python.h>`, zero `<hwy/highway.h>`, zero OS headers); private subsystem headers live beside their `.cpp` files in two-level subdirectories without modifying [`policy.toml`](../../../policy.toml):

```text
cpp/
├── include/
│   ├── substrate/
│   │   ├── substrate.hpp            # Single top-level umbrella header
│   │   ├── abi.hpp                  # Standard-layout binary ABI: val_slot, stream_view, step_cursor(1280B), sig_key(8B), cutpoint_desc, exc_range, rc_contract
│   │   ├── debug.hpp                # Zero-tax diagnostics ABI: prim_loc(8B), pc_loc(8B), compile_metrics(32B), step_observer, sym_record
│   │   ├── hwy_stencils_gen.hpp     # Build-generated stencils (preserves policy.toml exclude path)
│   │   ├── prim/{ops.def, ir.hpp, ssa_builder.hpp, stepper.hpp}
│   │   ├── mach/{ops.def, ir.hpp}   # Consumed only by backend and test_substrate
│   │   └── runtime/{arena.hpp, code_pool.hpp}
│   └── v16/
│       └── v16.hpp                  # Thin _v16 extension umbrella header
└── src/
    ├── substrate/                   # -UPy_BUILD_CORE, nm -u enforces 0 Py* / _Py* symbols
    │   ├── prim/{ssa_builder, simplify, container, ownership, resume_boxed}.cpp
    │   ├── mach/{lower_prim, reg_alloc.hpp, reg_alloc, arm64_scalar, arm64_vec, x86_64_scalar, x86_64_vec}.cpp
    │   ├── simd/{strip_kernels, stencil_splice}.cpp
    │   └── runtime/{code_pool, sym_table}.cpp
    └── v16/                         # v16::py adapter (stria::flat_map only)
        ├── module.cpp
        ├── cpython_core_island.cpp  # Sole Py_BUILD_CORE file permitted by policy.toml (v16::py::island)
        ├── runtime/{compat.hpp, manifest.cpp, registry.hpp, registry.cpp, dispatch.cpp, deopt_bridge.cpp}
        └── lift/{lift_common.hpp, py312.cpp, py313.cpp, py314.cpp, py315.cpp, py316.cpp}
```

## Core Engine SLOC Budget (vs `origin/main` @ `ff7c82a`)

| Subsystem | Current `ff7c82a` AST Core SLOC | Target AST Core SLOC | Target Physical Lines | Key Retired Legacy Modules |
|---|---:|---:|---:|---|
| `substrate` (`v16::prim` + `v16::substrate`) | `4,786` | `~6,400–6,900` | `~9,720` | `parallel_exec` (`unipar`), `diag_ledger` |
| `v16` (`v16::py` + 5 minor lifters + `island`) | `16,641` | `~1,600–1,900` | `~1,740` (~1,060 active/wheel) | `flat_ssa/*`, `py_runtime.hpp`, `swar_object`, `watcher_graph`, `entry_stub_table`, `ic_recipe`, `jit_dispatch` |
| **Total Core Engine** | **`21,427`** (`policy.toml` cap `27,500`) | **`~8,000–8,800`** | **`~11,460` full-tree `cpp/`** (`~10,780` active/wheel) | **`> 58%` net AST Core SLOC reduction** |
