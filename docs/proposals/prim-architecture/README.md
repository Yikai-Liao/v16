# PrimIR architecture

This directory contains the active PrimIR contract used by the conformance audit. The implementation is a general middle end for CPython 3.15 and later. Unsupported bytecode remains on the stock interpreter path.

- [prim-ir-and-abi.md](prim-ir-and-abi.md) is the authoritative operation, representation, ownership, and ABI contract.
- Runtime behavior and CPython compatibility are owned by [shared semantics](../../conformance/semantics.md) and the [engine reference](../../docs/design/engine.md).
- Benchmark registration and enabled slices are owned by [the benchmark registry](../../bench/python/suites/_registry.py).

The lifter recognizes operations by opcode, watcher state, and exact object identity. It does not select a path from function, variable, module, or benchmark names. Native entry is always optional; a rejected or invalidated unit delegates to CPython with the original arguments.
