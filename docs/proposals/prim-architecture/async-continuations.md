# Native work inside CPython coroutines

**Decision for D5.** CPython owns every observable coroutine and every suspension. V16 may compile a region in the running caller that spans several immediately completing awaits. Evaluate entry and call elimination together so the work saved can pay for the transfer. A suspended coroutine holds no V16 return address. The application keeps the same `await app(scope, receive, send)`, task factory and extensions.

This extends the [continuation contract](runtime-and-deopt.md#4-primresume_boxed-continuation-span_guard-raii-and-exc_range-d5). The [executable example](#executable-example) tests the boundary with a separately compiled C consumer. Production entry and automatic region selection remain open.

## Compatibility commitments

These are release requirements on **stock CPython 3.12 and later**, including free-threaded builds in the [D6 matrix](runtime-and-deopt.md#5-seven-runtime-compatibility-matrix-312--316t-and-cpython_core_islandcpp-d6). Native coverage is measured independently on each build.

* **`inspect.iscoroutine(coro)` agrees with stock Python.** Calling an ordinary `async def` without `yield` creates a real `types.CoroutineType` with the original code object. Creation leaves the body unexecuted. Existing references keep their identity through execution, suspension, observation, cancellation and completion. Custom awaitables, generator-based coroutines and async generators keep their own types and protocols.
* **100% CPython C-extension compatibility.** Every conforming extension that works on the same stock interpreter, ABI and platform must work unchanged with V16. No rebuild, adapter or cooperation is required. Preserve exact type tests, frame identity and ownership, reference lifetimes, re-entry, error state and finalization. Test the same wheel in both runs. Respect the host's [free-threading rules](https://docs.python.org/3.15/howto/free-threading-extensions.html) and report actual GIL state.
* **An unavailable optimization cannot weaken either commitment.** Keep the original host path whenever a reachable observation or recovery cannot be implemented. Make that decision before entering the affected region. No user-facing mode selects weaker semantics.

A coroutine-shaped extension object fails [`PyCoro_CheckExact`](https://docs.python.org/3.12/c-api/coro.html#c.PyCoro_CheckExact). Even before the first suspension, C code can take the current frame and retain the object returned by [`PyFrame_GetGenerator`](https://docs.python.org/3.12/c-api/frame.html#c.PyFrame_GetGenerator). Building a replacement chain at the first pending Future is already too late. Keep CPython's allocator, GC traversal, origin tracking, unawaited warning and close protocol.

## Where execution can enter V16

Calling a coroutine function creates an object. Driving that object executes its body. The [3.12 `SEND` implementation](https://github.com/python/cpython/blob/v3.12.10/Python/bytecodes.c#L825-L889) and [3.15 `SEND` implementation](https://github.com/python/cpython/blob/v3.15.2/Python/bytecodes.c#L1676-L1745) can enter the receiver's frame directly. Replacing a function's vectorcall target does not intercept those resumptions.

Keep [D2's cold rejection](runtime-and-deopt.md#1-four-state-function-lifecycle-passive-warmup-and-monitoring-gate-d2) for coroutine and generator factories. Ordinary synchronous callees still use D2 and D3 independently. They return or raise into the existing Python frame. Record those calls separately from native execution inside a coroutine body.

### One region in the caller

Start with a running caller whose next statement is `x = await fn(x, ready)`. A child might in turn await another child. Select a path that completes synchronously from the caller's current inputs. For example, in the function below the `True` path may qualify even if the `False` path blocks.

```python
async def fn(x, ready):
    if ready:
        return x + 1
    return await fetch(x)
```

An already bound exact boolean can select a branch without invoking Python. An arbitrary truth test can call `__bool__`, and addition can dispatch to user code. The following obligations apply to the **whole selected path**.

1. **Enter before the first omitted operation.** The host identifies the existing activation, original code, instruction and stack shape. Require a supported entry, no pending injection and valid D5 exit maps. After a prior wait, [the resume instruction can lead back to `SEND`](https://github.com/python/cpython/blob/v3.15.2/Python/codegen.c#L492-L514). Let CPython finish delegation before entering the next statement. Read current locals and preserve already evaluated operands.
2. **Prove completion before omitting a call.** Check target behavior, binding, closure cells, representations, dependency generation, recursion headroom and the conditions selecting the immediate path. A guard must be safe to evaluate at its new position. For example, [a dictionary lookup can invoke a stored key's equality method](https://github.com/python/cpython/blob/v3.15.2/Objects/dictobject.c#L1182-L1205) even for an exact dictionary and a string query. Never execute a speculative lookup, callback or `send` to discover whether it blocks.
3. **Prove that the missing objects and events cannot be observed.** Cover allocation failure, GC and finalizers, reference lifetimes, origin tracking, audit events, monitoring, C callbacks and concurrent inspection. Include [reference tracing](#an-observer-before-the-first-yield). A single entry check suffices only for facts proven stable until the last use. Split or decline a region if a callback, safepoint or another thread can invalidate those facts without a safe transfer first.
4. **Return to the same activation.** Lower the admitted work through ordinary SSA operations. Publish the result, ownership, stack and next event at the first unperformed operation. Preserve error attribution and traceback identity. An entry miss leaves the statement for CPython. A later exit follows [D5](runtime-and-deopt.md#one-activation-per-invocation) with the committed prefix intact. If an exit would need a missing child frame, exclude it before elision or retain the child from the start.

For the first implementation, keep the original caller untouched until the result is ready and admit only discardable work before publication. If a captured child changes into one that waits, enter the original call once and let CPython build the real delegation chain. A history of cache hits cannot justify reconstructing frames after a cache miss has already submitted I/O.

This requires no new suspension primitive, coroutine type, scheduler or suspended-code cache. A tuple return convention describes results of a completed call. It cannot describe a suspended activation.

**Existing ABI.** The [substrate ABI](https://github.com/Yikai-Liao/v16/blob/a808934750801e4c77792fd5392a74baa518c27e/cpp/include/substrate/abi.hpp#L25-L57) already names `V16_STATUS_SUSPENDED`, `V16_EXIT_SUSPENDED` and `V16_CURSOR_THROW_PENDING`. Leave them unused by synchronous regions. A caller must reject an incompatible result convention before linking. An unexpected suspension tag is a contract violation and cannot be treated as a pre-entry miss. A [step cursor](https://github.com/Yikai-Liao/v16/blob/a808934750801e4c77792fd5392a74baa518c27e/cpp/include/substrate/abi.hpp#L89-L117) contains pointers into the current activation. Copying its bytes cannot extend the lifetime of their targets.

### Qualifying an entry mechanism

Distinguish **how control reaches V16** from **who can update the frame**. D6 confines private frame operations to the audited island on supported builds. Access to a frame alone cannot trigger entry. Demonstrate both directions of control transfer on each build. Without that evidence, report zero native coverage inside coroutine bodies.

A [per-code monitoring event](https://docs.python.org/3.15/library/sys.monitoring.html#sys.monitoring.set_local_events) can exercise this transfer in a disposable process. CPython's [instrumented line dispatch](https://github.com/python/cpython/blob/v3.15.2/Python/bytecodes.c#L5949-L5977) follows a changed instruction pointer. This is a research fixture. The tool registration is observable, [the callback runs with tracing active](https://github.com/python/cpython/blob/v3.15.2/Python/instrumentation.c#L978-L1001) and [a debugger line jump](https://github.com/python/cpython/blob/v3.15.2/Objects/frameobject.c#L1651-L1842) can bind unrelated unbound locals. Keep D2's monitoring gate intact. Require coexistence with existing tools, including attach during execution, before shipping an entry.

Keep a per-interpreter [PEP 523 evaluator](https://peps.python.org/pep-0523/) out of the default design. It can interfere with another evaluator and disables the inlined delegation path above even for unrelated code. The [cost experiment](#local-cost-experiment) measures the price of forwarding every invocation. No bytecode rewriting, hidden coroutine driver or private event-loop entry is assumed.

## The boundary at an await

Consider one response. The server accepts the headers, then its `send` waits for buffer space. While it waits, another task replaces `scope["fn"]`.

```python
selected = scope["fn"]
await send({"type": "http.response.start", "status": 200})
old = selected(data)
new = scope["fn"](data)
```

The lookup that assigned `selected` already happened. The second lookup has yet to happen. Redoing both loses the original callable. Reusing the original for both ignores a real mutation. An explicit edit to the suspended frame can *also* change the local on [3.13+](https://peps.python.org/pep-0667/). The host frame owns the current binding. An evaluated operand already on the evaluation stack has its own identity.

| Point | Owner and required action |
|---|---|
| Enter a synchronous region | The host supplies current operands. Check the exact callee, representations, observation state and dependency generation under D3. A pre-entry miss executes the original operation once. |
| Leave the region | Finish or use D5 to recover the remaining synchronous work. Preserve the event position, consumed operands, live aliases, handled exception and any pending error. A call that raised has run. Deliver its error at the call site. |
| Before host delegation | The running CPython activation owns every surviving local, cell, evaluation slot and cleanup obligation. Complete the transfer before an arbitrary callback can observe them. The host performs awaitable conversion, delegation and exception handling. |
| Yield | CPython publishes its own frame and delegation chain and passes the actual yielded object to the driver. No native continuation is parked. A yield of `None` is real, as in [`asyncio.sleep(0)`](https://github.com/python/cpython/blob/v3.12.10/Lib/asyncio/tasks.py#L641-L657). |
| Return, raise or resume | The host consumes the outcome exactly once. A delegated operation can yield repeatedly, return without yielding or raise before its first yield. Resume the existing delegate. Re-enter native code only at a new admissible boundary with fresh guards. |

Treat each call into Python and each actual suspension as a loss of speculative facts. Preserve values whose source evaluation has committed. Distinguish a D3 entry miss from invalidation after an effect. If the original `send` is pending, detaching a unit can prevent future native entry. It can never justify another `send`, even if the first one ultimately [raises on disconnect](https://asgi.readthedocs.io/en/latest/specs/www.html#disconnected-client-send-exception).

**Ownership.** No scratch cursor, stack address, borrowed argument, critical section, raw backing pointer or V16-owned buffer export survives in a suspended activation. Release temporary resources according to D5. A source-level resource that must remain live belongs to its actual Python owner. Preserve stock reference timing at each observation. Reserve any fallible recovery state before a visible effect or refuse entry. Leave generated code through a pinned return path and release its execution pin from stable host code before yielding. Never store a machine PC in the coroutine. A long wait cannot by itself hold a retired generation live.

**Re-entry.** CPython arbitrates overlapping `send`, `throw` and `close`, including on free-threaded builds. Never hold a V16 lock while invoking a delegate, releasing an object that may finalize, or calling an extension. On resume use the current interpreter, thread and task context. The activation can outlive the thread that entered it. Retain no TLS pointer across the boundary.

**Cancellation.** The task and event loop decide when cancellation is delivered. The delegate may catch it, suspend in `finally`, replace the error or return. Preserve `sys.exception()`, traceback order, `contextvars` and cleanup effects. A cancellation request alone authorizes neither a second injection nor forced destruction. Keep the caller's [task execution policy](https://docs.python.org/3.12/library/asyncio-task.html#eager-task-factory).

## Proof and acceptance

At each handoff relate the native state and the CPython activation by the **same committed trace and next operation**. The relation includes the original code, active frame and delegate identities, named bindings, already evaluated operands, exception stack, next monitoring event, resources and currently valid dependency facts. Use D5's `resume_graph`, `slot_map` and event positions for the synchronous part. There is no second mutable description of a parked task.

* Prove that one admitted region returns the corresponding result, delivers the corresponding error or transfers at a valid cutpoint. Check the actual emitted instructions and exit map. Establish that the host can continue without consulting retired code.
* For each eliminated child, identify the original creation, delegation and completion sites in the pre-optimization graph. Show that every path admitted by the emitted guards reaches completion without yielding or exposing the child. Check the caller state at the join. Replacing the guard with unconditional success must fail on an input that blocks or exposes a child.
* Compose over any number of host steps, including callbacks, observation and invalidation. The next entry has to establish its premises anew. Match finite event prefixes even for an operation that never completes.
* Prove reclamation separately. Close admission to a retired generation and prove each exiting invocation releases its execution pin. Assuming existing users eventually exit, other owners release their pins and the reclaimer runs fairly, every such generation must eventually be reclaimed. Merely showing a path to reclamation from every state (`AG EF free`) permits another path that spins forever. Inject a leaked pin and require failure.

Use [D20's evidence rules](semantic-verification.md#release-evidence) for the actual build, site, generation, machine range and invocation. Compare with independent stock executions at the first different event. An unchanged result from a host-only execution provides compatibility evidence. It earns no native coverage.

| Boundary | Observation and defect the test must detect |
|---|---|
| Creation and running callback | Compare Python classification, exact C type, `cr_code`, `cr_origin`, frame owner and caller chain. Retain the frame before the first yield. Substituting a proxy or recreating the frame must fail. |
| Immediate calls | Establish the admitted path, then replace an interior closure cell with a blocking child. Check the actual owners down `cr_await`. Let a delegate yield twice and require zero entries into the next region until completion. Force a miss separately by enabling a reference tracer. |
| Suspension and invalidation | Delay the first response, replace the binding, edit a local independently, detach the unit and retire it before resume. Detect replayed headers, discarded operands, old lookups and stale generation access. |
| Driver and cleanup | Compare immediate return, a bare yield, repeated waits, cancellation caught or propagated, `throw`, `close` and a failing cleanup. Detect missed or duplicated effects even if the final body matches. |
| Observation and lifetime | Attach tracing or monitoring during a wait. Retain a traceback, form a cycle, drop an unstarted coroutine and re-enter from a finalizer. Compare events, warnings, weakrefs and mortal ownership against the same host build. |
| Free threading and extensions | Run unchanged binary consumers, concurrent resumption attempts and retirement with a delayed reader. Check legal host outcomes, no stale reads, no premature unmapping and no GIL change attributable to V16. |

### Retirement while the sender waits

Use a real [code pool](https://github.com/Yikai-Liao/v16/blob/a808934750801e4c77792fd5392a74baa518c27e/cpp/include/substrate/runtime/code_pool.hpp#L59-L84) with an isolated dispatch slot. This schedule distinguishes a leaked execution pin from a reader that legitimately delays reclamation.

1. Publish a unit computing `x + 1`. Pin it, call it on 100 and release its execution pin after the native return. Submit 101 once to a sender that waits on a Future.
2. While the task remains suspended, remove the unit from the slot, mark it detached and release the publishing pin. With no other reader, require the [reclaim callback](https://github.com/Yikai-Liao/v16/blob/a808934750801e4c77792fd5392a74baa518c27e/cpp/src/substrate/runtime/code_pool.cpp#L686-L710) before waking the task. Repeat with an independent reader pinned across retirement. In this case require the callback only after that reader leaves. Unit reclamation need not unmap an entire shared slab.
3. Publish a unit computing `x + 7` for the next dynamic lookup. On wake the task must obtain 108 from a fresh pin. Also leave the slot empty to force a miss, and separately cancel before wake to prohibit that second call. Require one cleanup, no second submission and balanced allocations and reclaims after draining each run.

### Executable example

Run [the Python scenario](async_example.py) from the repository root on Linux or macOS with a C11 compiler and matching Python headers. It builds [the extension](async_consumer.c) in a temporary directory. It imports no V16 implementation.

```sh
for version in 3.12 3.13 3.14 3.15 3.15t; do
  uv run --no-project --python "$version" python -I -S docs/proposals/prim-architecture/async_example.py || exit 1
done
```

Both arms run an ordinary `async def` using `asyncio.create_task`. The same C consumer checks the live and suspended frame owners. The candidate calls a C reduction only for the original callable and exact bounded `bytes`. A declined operation runs through Python. The reference uses normal Python dispatch throughout. The independent expected transcript checks both arms, including whether the C region ran.

For `b"ab"` the sum is 195 and the replacement returns length 2. Rebinding the mapping during the wait must produce `(195, 2)`. Editing only `frame.f_locals["selected"]` without tracing gives `(195, 195)` on 3.12 and `(2, 195)` on 3.13+. A subclass with a different iterator must use it twice. Cancellation and disconnect after headers must run the asynchronous cleanup once and produce no body in this example.

To check sensitivity, change just the candidate. Reuse `selected` for the second lookup, reload both callables from the mapping or relax `PyBytes_CheckExact` to `PyBytes_Check`. Each must change the observed result or callback sequence. A stale copy of the original local is detectable by the local-edit case only on 3.13+.

The C function stands in for a completed synchronous region. The example exercises real CPython delivery and a guard miss. It cannot certify a compiler, watcher, native resume, cross-thread schedule or every extension.

### An observer before the first yield

On 3.13+ the example also uses [`PyRefTracer`](https://docs.python.org/3.13/c-api/init.html#c.PyRefTracer_SetTracer) in a fresh single-threaded process. The outer coroutine already exists when the C consumer starts observing. A child returns immediately. Removing the child preserves the integer answer and loses its creation event. This negative control isolates an observation that checks of the outer type, frame and answer all miss. The tracer is runtime-wide. Leave other tracers untouched and keep observation out of timed runs. On 3.12 retain the existing identity and suspension tests.

## FastAPI and performance decisions

Use FastAPI as an independent application. Its [function and request exit stacks](https://github.com/fastapi/fastapi/blob/0.139.2/fastapi/routing.py#L133-L138) and [middleware stack](https://github.com/fastapi/fastapi/blob/0.139.2/fastapi/middleware/asyncexitstack.py#L16-L18) escape into `scope`. A route without generator dependencies can register cleanup. [Form handling](https://github.com/fastapi/fastapi/blob/0.139.2/fastapi/routing.py#L418-L425) does so itself. Verify cleanup on both sides of the response, including cancellation after headers. Never infer an empty stack from the dependency graph or specialize by framework name.

1. Compare **the same application** on stock and V16. Pin Python, wheels, CPU, ISA, GIL state, task factory, inputs and server configuration. Use fresh scopes, varying paths, headers and bodies. Compare ordered ASGI messages, exceptions and cleanup outside timing. Include dependencies, overrides, middleware, streaming, backpressure, errors and cancellation. Separate handwritten ASGI and other frameworks as different workloads.
2. Measure synchronous completion, task scheduling with a controlled wait distribution, and a real socket server separately. Report paired cold and warm times, completions per second, tail latency, peak memory and all regressions under the [benchmark protocol](../../development/benchmarking.md). Only the server experiment measures HTTP throughput. Count actual allocations, maximum simultaneous depth, native regions and misses in independent diagnostic runs. Profile call counts cannot supply those quantities.
3. Spend complexity where the complete request benefits. If the optimized fraction is `p`, even eliminating it costs at least `1 − p` of baseline time with the rest unchanged. A 68× improvement would require removing over 98.5% of the original cost. Require evidence of that work before budgeting extra machinery. Count the CPython bridge in [Core SLOC](../../../policy.toml).

Measure entry overhead, work saved inside the region and time saved per complete request independently. Pair an unchanged caller with an empty handoff, then with guarded native execution. Include unsuccessful entries, unrelated workloads and compilation costs. A synthetic chain added to an endpoint can measure how much of a local gain survives in the request. Require a separate benefit on an unchanged application before enabling the optimization. If entry dominates, consider a wider proved region covering argument handling and data operations, or leave the path with CPython. No fixed call depth establishes profitability.

### Local cost experiment

Run [the comparison](async_cost.py) in a fresh, single-threaded process. It temporarily replaces the interpreter's frame evaluator with [a forwarding function](async_eval.c) that never reads frame contents. The application and the compatibility example never need that hook. The optional FastAPI case also checks three observable exit stacks on completion and cancellation during the first send.

```sh
example=docs/proposals/prim-architecture/async_cost.py
PYTHON_JIT=0 uv run --no-project --python 3.12 python "$example"
PYTHON_JIT=0 uv run --no-project --python 3.14 \
  --with fastapi==0.136.1 --with starlette==1.3.1 --with pydantic==2.13.4 \
  python "$example" --fastapi
```

The script alternates order within one process, warms each arm and reports the median of 20 paired **candidate time / reference time** ratios. Above 1 means slower. The forwarding pairs hold the Python work fixed. The two body-size pairs leave the evaluator alone and replace only the reduction in one FastAPI route. Compare the entire ordered ASGI response outside timing. These local comparisons isolate design costs. They measure neither an installed JIT nor a network server.
