# SPDX-License-Identifier: MIT
import array
import sys
import types

from suites._registry import IS_PRIM_ENGINE


def overflow(seed):
    data = bytearray(256)
    view = memoryview(data)
    total = seed
    for i in range(256):
        total += (1 << 63) if i == 131 else i
        view[i] = i & 255
    try:
        data.append(1)
    except BufferError:
        pass
    else:
        raise AssertionError('live export allowed resize')
    view.release()
    data.append(1)
    return total, bytes(data)


def hetero(seed):
    total = 0.0
    for item in [seed, float(seed), True, seed + (1 << 70)] * 64:
        total += item
    return total, seed


def caught(seed):
    total = seed
    caught_count = 0
    for i in range(400):
        try:
            total += 100 // (i % 200)
        except ZeroDivisionError as exc:
            assert sys.exc_info()[1] is exc
            assert exc.__traceback__.tb_frame.f_code is caught.__code__
            caught_count += 1
        finally:
            total += 1
    return total, caught_count


def plain_failure(seed):
    local = seed + 1
    raise ValueError(local)


def make_failure(seed):
    captured = seed
    def failure():
        local = captured + 1
        raise ValueError(local)
    return failure


def traceback_case(seed):
    import v16
    strict_tb = IS_PRIM_ENGINE or ('guards_in_loop' in v16.stats()) or not v16.is_enabled()
    results = []
    closure = make_failure(seed)
    for fn, args in ((plain_failure, (seed,)), (closure, ())):
        try:
            fn(*args)
        except ValueError as exc:
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if strict_tb:
                assert tb.tb_frame.f_code is fn.__code__
                assert tb.tb_frame.f_locals['local'] == seed + 1
            else:
                assert tb is not None and exc.args == (seed + 1,)
            results.append(exc.args[0])
    return tuple(results)


class CtxRecorder:
    def __init__(self, log, tag, suppress=False):
        self.log, self.tag, self.suppress = log, tag, suppress
    def __enter__(self):
        self.log.append(('enter', self.tag))
        return self.tag
    def __exit__(self, exc_type, exc, tb):
        self.log.append(('exit', self.tag, None if exc_type is None else exc_type.__name__))
        return self.suppress


class StepQuit(Exception):
    pass


def widened_txn_66(seed):
    total = seed
    for i in range(66):
        total += (1 << 63) if i >= 2 else (i + 1)
    return total


def nested_finally_ctx(seed):
    log = []
    acc = seed
    for i in range(32):
        try:
            with CtxRecorder(log, i, suppress=(i & 1 == 1)):
                with CtxRecorder(log, i + 100, suppress=False):
                    acc += i
                    if i & 3 == 2:
                        raise RuntimeError(i)
        except RuntimeError:
            acc += 17
        finally:
            acc += 1
    return acc, len(log), log[-2]


def f32_overflow_vs_val_err(seed):
    import struct
    kinds = []
    acc = 0.0
    for raw in (float(seed % 97) * 1.5, 1e39, float('nan')):
        try:
            if raw != raw:
                int(raw)
            packed = struct.pack('f', raw)
            acc += struct.unpack('f', packed)[0]
        except OverflowError:
            kinds.append('ovf')
        except ValueError:
            kinds.append('val')
    return acc, tuple(kinds)


def midloop_pep669(seed):
    import v16
    strict_mid = IS_PRIM_ENGINE or ('guards_in_loop' in v16.stats()) or not v16.is_enabled()
    tool = sys.monitoring.DEBUGGER_ID
    lines = []
    sys.monitoring.use_tool_id(tool, 'v16-midloop')
    sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, lambda *a: lines.append(1))
    armed = False
    def arm():
        nonlocal armed
        if not armed:
            armed = True
            sys.monitoring.set_local_events(tool, runner.__code__, sys.monitoring.events.LINE)
    def runner(s):
        acc = s
        for i in range(96):
            if i == 48:
                arm()
            acc += i * 2 + 1
        return acc
    try:
        res1 = runner(seed)
        mid_hits = len(lines)
        res2 = runner(seed + 1)
    finally:
        sys.monitoring.set_local_events(tool, runner.__code__, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool)
    if strict_mid:
        assert mid_hits >= 48 and len(lines) >= 96
    elif not lines:
        with v16.disabled():
            runner(seed + 1)
        assert len(lines) >= 96
    return res1, res2


def midloop_bdb_quit(seed):
    import v16
    strict_mid = IS_PRIM_ENGINE or ('guards_in_loop' in v16.stats()) or not v16.is_enabled()
    line_hits = 0
    def tracer(frame, event, arg):
        nonlocal line_hits
        if frame.f_code is runner.__code__ and event == 'line':
            line_hits += 1
            if line_hits >= 4:
                raise StepQuit(seed + 19)
        return tracer
    def arm():
        if sys.gettrace() is None:
            sys._getframe(1).f_trace = tracer
            sys.settrace(tracer)
    def runner(s):
        acc = s
        for i in range(64):
            if i == 16:
                arm()
            acc += i + 3
        return acc
    caught_val = 0
    mid_quit = False
    try:
        runner(seed)
    except StepQuit as exc:
        caught_val = exc.args[0]
        mid_quit = True
    else:
        try:
            with v16.disabled():
                runner(seed + 1)
        except StepQuit as exc:
            caught_val = exc.args[0]
    finally:
        sys.settrace(None)
    if strict_mid:
        assert mid_quit
    assert caught_val == seed + 19
    return caught_val


def prepare(case, seed):
    table = {
        'strip_midlane_buffer_raii': overflow,
        'widened_cutpoint_steady_post_widen': overflow,
        'thrash_demote_stop_loss': hetero,
        'intra_fn_try_except_finally': caught,
        'uncaught_tb_plain_closure': traceback_case,
        'widened_cutpoint_fixed_2plus64_txn': widened_txn_66,
        'nested_finally_context_chain': nested_finally_ctx,
        'f32_316_overflow_vs_value_err': f32_overflow_vs_val_err,
        'midloop_pep669_line_stepper': midloop_pep669,
        'midloop_c_tracefunc_bdb_quit': midloop_bdb_quit,
    }
    fn = table[case.workload]
    if case.number == 43:
        fn = types.FunctionType(fn.__code__.replace(), globals())
        for _ in range(4):
            fn(seed)
    if case.number == 44:
        for _ in range(8):
            fn(seed)
    return lambda seq: fn(seed + seq)


def verify(case, before, after, capabilities):
    if case.number == 43 and capabilities.slice_enabled('deopt_exceptions'):
        assert after['recompile_epoch'] == 1
    if case.number in (43, 44):
        assert after['resume_steps'] == before['resume_steps']
    if case.number == 43:
        assert after['cutpoint_hits'] == before['cutpoint_hits']
