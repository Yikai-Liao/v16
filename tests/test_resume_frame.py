# SPDX-License-Identifier: MIT
"""Live witnesses for the private frame-resume boundary."""

import dis
import sys

import pytest
from v16 import _v16


def _slot(tag, a=0, b=0, c=0, obj=None):
    return (tag, a, b, c, obj)


def _resume(fn, pc, locals=(), stack=()):
    return _v16._test_resume_frame(fn, pc, list(locals), list(stack))


def _after_instruction(fn, opname):
    return next(i.offset // 2 for i in dis.get_instructions(fn) if i.opname == opname)


def test_resume_rejects_before_first_traceable_instruction():
    def target(x):
        return x + 1

    with pytest.raises(ValueError):
        _resume(target, 0xFFFFFFFF)


def test_resume_rejects_generator_and_coroutine():
    def gen():
        yield 1

    async def coro():
        return 1

    for fn in (gen, coro):
        with pytest.raises(ValueError):
            _resume(fn, 1)


def test_resume_exception_unwind_and_refcount():
    import gc

    def boom(x, y):
        return x // y

    div_pc = _after_instruction(boom, "BINARY_OP")
    token = object()
    gc.collect()
    before = sys.getrefcount(token)
    for _ in range(1000):
        with pytest.raises(ZeroDivisionError) as exc_info:
            _resume(
                boom,
                div_pc,
                [_slot(_v16.DEOPT_I64, 10), _slot(_v16.DEOPT_BORROWED_OBJ, obj=token)],
                [_slot(_v16.DEOPT_I64, 10), _slot(_v16.DEOPT_I64, 0)],
            )
        tb = exc_info.value.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        assert tb.tb_frame.f_code is boom.__code__
        del exc_info, tb
    gc.collect()
    assert sys.getrefcount(token) == before


def test_resume_closure_and_rejects_copy_free_vars_pc():
    def make_adder(k):
        def inner(x):
            return x + k

        return inner

    cl = make_adder(100)
    load_pc = next(
        i.offset // 2 for i in dis.get_instructions(cl) if i.opname in ("LOAD_FAST_BORROW", "LOAD_FAST")
    )
    assert _resume(cl, load_pc, [_slot(_v16.DEOPT_I64, 7)]) == 107
    with pytest.raises(ValueError):
        _resume(cl, 0, [_slot(_v16.DEOPT_I64, 7)])


def test_resume_recursion_limit_and_headroom_recovery():
    def make_adder(k):
        def inner(x):
            return x + k

        return inner

    cl = make_adder(100)
    add_pc = next(
        i.offset // 2 for i in dis.get_instructions(cl) if i.opname in ("LOAD_FAST_BORROW", "LOAD_FAST")
    )

    def rec(n):
        if n <= 0:
            return 0
        return 1 + _resume(rec, rec_pc, [_slot(_v16.DEOPT_I64, n - 1)])

    rec_pc = next(
        i.offset // 2 for i in dis.get_instructions(rec) if i.opname in ("LOAD_FAST_BORROW", "LOAD_FAST")
    )
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(120)
    try:
        assert rec(40) == 40
        headroom_val = None
        try:
            rec(200)
            pytest.fail("expected RecursionError")
        except RecursionError:
            headroom_val = _resume(cl, add_pc, [_slot(_v16.DEOPT_I64, 5)])
        assert headroom_val == 105
    finally:
        sys.setrecursionlimit(old_limit)


def test_resume_preserves_borrowed_local_lifetime():
    def target(value):
        return value

    value = object()
    before = sys.getrefcount(value)
    pc = _after_instruction(target, "RESUME")
    for _ in range(1000):
        assert _resume(target, pc, [_slot(_v16.DEOPT_BORROWED_OBJ, obj=value)]) is value
    assert sys.getrefcount(value) == before


def test_resume_line_event_on_uninterpreted_function():
    def target(i, total):
        while i < 3:
            total += i
            i += 1
        return total

    tool = sys.monitoring.DEBUGGER_ID
    seen = []
    sys.monitoring.use_tool_id(tool, "v16-resume-frame-witness")
    try:
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, lambda *args: seen.append(args))
        sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
        pc = _after_instruction(target, "RESUME")
        assert _resume(target, pc, [_slot(_v16.DEOPT_I64, 0), _slot(_v16.DEOPT_I64, 0)]) == 3
        assert seen
    finally:
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool)


def test_resume_rejects_invalid_function_context():
    with pytest.raises(AttributeError):
        _resume(1, 1)


def test_resume_range_iter_witness():
    def target(total, it):
        for value in it:
            total += value
        return total

    pc = _after_instruction(target, "FOR_ITER")
    # Resume at FOR_ITER with the iterator and accumulator initialized.
    assert _resume(target, pc, [_slot(_v16.DEOPT_I64, 0)], [_slot(_v16.DEOPT_RANGE_ITER, 5, 10, 1)]) == 35
