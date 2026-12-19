# SPDX-License-Identifier: MIT
import gc
import sys
import types


def leaf0():
    return 1


def leaf1(a):
    return a + leaf0()


def leaf2(a, b):
    return a + b


def leaf3(a, b, c):
    return a + b + c


def leaf4(a, b, c, d):
    return a + b + c + d


def leaf5(a, b, c, d, e):
    return a + b + c + d + e


def leaf6(a, b, c, d, e, f):
    return a + b + c + d + e + f


LEAVES = (leaf0, leaf1, leaf2, leaf3, leaf4, leaf5, leaf6)


def short_chain(seed):
    value = seed
    for i in range(100):
        argc = i % 7
        value += LEAVES[argc](*([value & 255] * argc))
    return value


def defaults(a, b=3, *, c=5):
    return a + b + c


class Callable:
    def __call__(self, x, *, bonus=2):
        return defaults(x, c=bonus)


def kw_chain(seed):
    obj = Callable()
    value = seed
    for i in range(100):
        value = obj(value, bonus=i)
    return value


def generator(value, *args, **kwargs):
    yield value + sum(args) + sum(kwargs.values())


async def coroutine(value):
    return value + 1


def rejected(seed):
    acc = 0
    for i in range(32):
        acc += next(generator(seed, i, extra=2))
        coro = coroutine(seed + i)
        try:
            coro.send(None)
        except StopIteration as exc:
            acc += exc.value
    return acc


def loop(n, bias):
    value = bias
    for i in range(n):
        value += i * 3
    return value


def monitoring(seed):
    events = []
    def trace(frame, event, arg):
        events.append(event)
        return trace
    def profile(frame, event, arg):
        events.append(event)
    sys.settrace(trace)
    sys.setprofile(profile)
    try:
        first = loop(32, seed)
        len(events)
    finally:
        sys.settrace(None)
        sys.setprofile(None)
    assert 'line' in events and 'c_call' in events
    tool = sys.monitoring.PROFILER_ID
    sys.monitoring.use_tool_id(tool, 'v16-bench')
    calls = []
    sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, lambda *args: calls.append(1))
    try:
        sys.monitoring.set_local_events(tool, loop.__code__, sys.monitoring.events.LINE)
        second = loop(32, seed)
    finally:
        sys.monitoring.set_local_events(tool, loop.__code__, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool)
    assert calls
    return first, second, loop(32, seed)


def setprofile_overhead(seed):
    calls = 0
    def profile(frame, event, arg):
        nonlocal calls
        calls += 1
    sys.setprofile(profile)
    try:
        val = loop(64, seed)
    finally:
        sys.setprofile(None)
    return val, calls


def debug_step_attach(seed):
    tool = sys.monitoring.PROFILER_ID
    hits = []
    sys.monitoring.use_tool_id(tool, 'v16-step')
    sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, lambda *args: hits.append(1))
    try:
        sys.monitoring.set_local_events(tool, loop.__code__, sys.monitoring.events.LINE)
        val = loop(48, seed)
    finally:
        sys.monitoring.set_local_events(tool, loop.__code__, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool)
    return val, len(hits)


class Cold:
    def __init__(self, seed, churn=False, count=8, warmup_calls=2):
        self.seed, self.churn, self.count, self.warmup_calls = seed, churn, count, warmup_calls
        self.batches = []

    def _fresh_group(self):
        return [types.FunctionType(loop.__code__.replace(), globals()) for _ in range(self.count)]

    def restore(self, batch):
        self.batches = [self._fresh_group() for _ in range(batch)]
        leaf0()

    def __call__(self, seq):
        functions = self.batches.pop(0) if self.batches else self._fresh_group()
        total = 0
        for fn in functions:
            for _ in range(self.warmup_calls - 1):
                fn(64, self.seed + seq)
            total += fn(64, self.seed + seq)
        if self.churn:
            del fn, functions
            gc.collect()
        return total, self.warmup_calls, self.churn


def prepare(case, seed):
    if case.workload in ('sync_compile_latency', 'subpage_reclaim_churn', 'import_2k_fns'):
        return Cold(seed, case.workload == 'subpage_reclaim_churn', 2000 if case.workload == 'import_2k_fns' else 8)
    if case.workload.startswith('warmup_k'):
        k = int(case.workload.removeprefix('warmup_k'))
        return Cold(seed, False, 4, warmup_calls=max(2, k))
    fn = {
        'uncompiled_leaf_exact': short_chain,
        'uncompiled_kw_defaults': kw_chain,
        'rejected_generator_coro': rejected,
        'monitoring_and_trace_recovery': monitoring,
        'setprofile_active_overhead': setprofile_overhead,
        'debug_step_line_attach': debug_step_attach,
    }[case.workload]
    return lambda seq: fn(seed + seq)


def verify(case, before, after, capabilities):
    if case.number in (1, 2):
        assert after['compiled_fns'] == before['compiled_fns']
    if case.number == 3:
        assert after['fn_meta_allocs'] == before['fn_meta_allocs']
    if case.number == 4:
        assert after['resume_steps'] == before['resume_steps']
    if case.number == 5:
        if capabilities.prim_metrics:
            assert after['unit_allocs'] - before['unit_allocs'] >= 1
        else:
            assert after['compiled_fns'] - before['compiled_fns'] >= 1
    if case.number == 6:
        assert after['unit_allocs'] - before['unit_allocs'] == after['unit_reclaims'] - before['unit_reclaims']
