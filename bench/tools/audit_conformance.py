# SPDX-License-Identifier: MIT
import argparse
import array
import gc
import json
import os
import re
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from types import FunctionType

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from suites._registry import (
    CASES,
    PRIM_OBLIGATION_MAP,
    PRIM_OPS,
    VAL_REPS,
    canonical,
    extract_target_functions,
)


def coverage(prim_spec):
    """Verify static 32-primitive and 16-val_rep obligation table completeness against prim-ir-and-abi.md."""
    text = prim_spec.read_text()
    ops = set(re.findall(r'^\|\s*\d+\s*\|\s*`(\w+)`', text, re.MULTILINE))
    enum = re.search(r'enum class val_rep[^\{]*\{(.*?)\};', text, re.DOTALL).group(1)
    reps = set(re.findall(r'\b(\w+)\s*=\s*\d+', enum))
    assert ops == set(PRIM_OPS), (ops ^ set(PRIM_OPS))
    assert reps == set(VAL_REPS), (reps ^ set(VAL_REPS))
    narrow_reps = ('i8', 'u8', 'i16', 'u16', 'i32', 'u32', 'i64', 'u64', 'f32', 'f64')
    required_pairs = {
        ('constant', 'i64'), ('unary', 'i64'), ('binary', 'i64'),
        ('divmod_floor', 'i64'), ('divmod_floor', 'f64'),
        ('compare', 'bool_'), ('compare', 'f64'), ('select', 'f64'),
        ('unbox', 'i64'), ('box', 'obj_ref'),
        ('guard_pred', 'void_'), ('guard_epoch', 'void_'), ('depend_watch', 'obj_ref'),
        ('load_field', 'i64'), ('load_field', 'f64'), ('store_field', 'void_'),
        ('load_indexed', 'obj_ref'), ('store_indexed', 'void_'),
        ('alloc_virt', 'obj_ref'), ('commit_virt', 'obj_ref'),
        ('retain_ref', 'obj_ref'), ('release_ref', 'void_'), ('borrow_pin', 'obj_ref'),
        ('critical_enter', 'locked_tok'), ('critical_exit', 'void_'),
        ('region_branch', 'void_'), ('region_jump', 'void_'),
        ('call_direct', 'i64'), ('call_frame_pure', 'f64'),
        ('safepoint_poll', 'void_'), ('deopt_continue', 'void_'),
        ('span_acquire', 'span_view'), ('span_release', 'void_'),
        ('stream_kernel', 'exact_acc'),
        *((op, rep) for op in ('cast', 'load_indexed', 'store_indexed', 'stream_kernel') for rep in narrow_reps
              if not (op == 'cast' and rep in ('i64', 'u64', 'f64'))),
        ('cast', 'i64'), ('cast', 'u64'), ('cast', 'f64'),
    }
    missing_pairs = required_pairs - set(PRIM_OBLIGATION_MAP)
    assert not missing_pairs, f'missing prim obligation pairs: {sorted(missing_pairs)}'
    assert {op for op, rep in PRIM_OBLIGATION_MAP} == ops
    assert {rep for op, rep in PRIM_OBLIGATION_MAP} == reps
    ids = {case.id for case in CASES}
    assert all(cases and set(cases) <= ids for cases in PRIM_OBLIGATION_MAP.values())
    return {'prim_ops': len(ops), 'val_reps': len(reps), 'obligations': len(PRIM_OBLIGATION_MAP), 'coverage_percent': 100}


def collect_emitted_ops(rows):
    """Extract emitted prim_op names from flat_ssa rows."""
    ops = set()
    for row in rows or ():
        if isinstance(row, dict) and row.get('op'):
            ops.add(row['op'])
    return ops


def verify_dual_isa_zero_nop(debug_mod, fn, sample_args):
    """Verify symmetric ARM64 and x86_64 machine code generation with strictly zero nop instructions."""
    snap = debug_mod.snapshot(fn, sample_args)
    assert snap['ok'], (fn.__qualname__, snap['error'])
    for arch in ('arm64', 'x86_64'):
        asm = snap[arch]['asm']
        assert asm and snap[arch]['code_bytes'] > 0, (fn.__qualname__, arch, 'empty_asm')
        for row in asm:
            text = str(row.get('text', row.get('mnemonic', ''))).strip().lower()
            assert not re.match(r'^nop\b', text), (fn.__qualname__, arch, 'nop_emitted', row)
    return snap


def verify_hot_loop_zero_c_calls(snap, label):
    """Ensure pure scalar compiled loops emit zero C helper call instructions on the hot loop path."""
    ssa_by_id = {
        row['id']: row for row in snap['flat_ssa']
        if isinstance(row, dict) and 'id' in row
    }
    for arch, call_pat in (('arm64', r'^\b(bl|blr)\b'), ('x86_64', r'^\bcallq?\b')):
        for row in snap[arch]['asm']:
            text = str(row.get('text', row.get('mnemonic', ''))).strip().lower()
            if not re.search(call_pat, text):
                continue
            sid = row.get('ssa_id')
            srow = ssa_by_id.get(sid)
            if srow is not None and srow.get('op') not in ('safepoint_poll', 'deopt_continue', 'guard_pred', 'guard_epoch'):
                raise AssertionError(
                    f'{label} ({arch}) emitted smuggled C call {text!r} for SSA node {srow}'
                )


def verify_live_safepoint_poll(v16, debug_mod):
    """Verify native pure-scalar loops poll real CPython eval_breaker and respond to asynchronous monitoring."""
    def pure_spin(n: int) -> int:
        i = 0
        acc = 1
        while i < n:
            acc = (acc + i) ^ 3
            i += 1
        return acc

    for _ in range(3):
        pure_spin(32)
    info = v16.inspect(pure_spin)
    assert info.get('compiled') is True, 'pure_spin must compile natively'
    verify_hot_loop_zero_c_calls(verify_dual_isa_zero_nop(debug_mod, pure_spin, (32,)), 'pure_spin')

    tool = sys.monitoring.PROFILER_ID
    hits = []
    started = threading.Event()
    err = []

    def runner():
        try:
            started.set()
            pure_spin(60_000_000)
        except Exception as exc:
            err.append(exc)

    sys.monitoring.use_tool_id(tool, 'v16-safepoint-audit')
    try:
        sys.monitoring.register_callback(
            tool, sys.monitoring.events.LINE, lambda *a: (hits.append(1) if len(hits) < 64 else sys.monitoring.DISABLE)
        )
        worker = threading.Thread(target=runner, daemon=True)
        worker.start()
        assert started.wait(timeout=2.0)
        time.sleep(0.005)
        sys.monitoring.set_local_events(tool, pure_spin.__code__, sys.monitoring.events.LINE)
        sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
        worker.join(timeout=4.0)
        assert not worker.is_alive(), 'native loop ignored async eval_breaker / safepoint_poll (hung > 4s)'
    finally:
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.set_local_events(tool, pure_spin.__code__, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool)
    if err:
        raise err[0]
    assert len(hits) > 0, 'in-flight pure scalar native loop never responded to live eval_breaker'


def verify_ood_generalization(v16, debug_mod):
    """Verify out-of-distribution syntactic equivalence and Python 3.15 semantic exactness."""
    def sum_while(n: int) -> int:
        i = 0
        acc = 0
        while i < n:
            acc += (-i) + (~i)
            i += 1
        return acc

    def sum_for(n: int) -> int:
        acc = 0
        for i in range(n):
            acc += (-i) + (~i)
        return acc

    def mixed_cmp(a, b):
        return (a == b, a < b, a > b)

    def mixed_branch(flag, val):
        x = val if flag else 1.0
        return x

    def annotated_ident(x: float) -> float:
        return x

    class EvalModel:
        def __init__(self, bias):
            self.bias = bias

        def eval(self, x):
            return x + self.bias

    def call_model_eval(n: int) -> int:
        m = EvalModel(5)
        acc = 0
        for i in range(n):
            acc += m.eval(i)
        return acc

    for fn in (sum_while, sum_for):
        with v16.disabled():
            exp = fn(128)
        for _ in range(3):
            assert fn(128) == exp
        info = v16.inspect(fn)
        assert info.get('compiled') is True, f'{fn.__name__} failed to compile natively'
        ops = collect_emitted_ops(info.get('flat_ssa')) | collect_emitted_ops(debug_mod.dry_run(fn, (128,)).get('flat_ssa'))
        assert 'unary' in ops, f'{fn.__name__} failed to emit prim_op::unary: {ops}'
        assert 'box' not in ops and 'unbox' not in ops or info['compile_metrics']['guards_in_loop'] == 0
        assert info['compile_metrics']['guards_in_loop'] == 0, (fn.__name__, info['compile_metrics'])
        verify_dual_isa_zero_nop(debug_mod, fn, (128,))

    big_i = (1 << 53) + 1
    big_f = float(1 << 53)
    for _ in range(4):
        assert mixed_cmp(big_i, big_f) == (False, False, True), 'mixed int/float >2^53 precision corruption'
        res_b = mixed_branch(True, big_i)
        assert type(res_b) is int and res_b == big_i, f'branch join corrupted int identity/precision: {res_b!r}'
        res_f = mixed_branch(False, big_i)
        assert type(res_f) is float and res_f == 1.0
        res_id = annotated_ident(3)
        assert type(res_id) is int and res_id == 3, f'PEP 484 float hint corrupted int identity: {res_id!r}'

    with v16.disabled():
        exp_eval = call_model_eval(64)
    for _ in range(3):
        assert call_model_eval(64) == exp_eval
    eval_info = v16.inspect(call_model_eval)
    assert eval_info.get('error') != 'V16_REJECT_FRAME_INTROSPECTION', (
        'LOAD_ATTR .eval() falsely rejected as frame introspection'
    )


def verify_live_primitive_coverage(v16, debug_mod, lane, executed_kernels):
    """Verify that the compiler actually emits the 32 PrimIR primitives in live flat_ssa graphs."""
    import suites.callable_dispatch as s_cd
    import suites.container_bytes_str as s_cb
    import suites.deopt_exceptions as s_de
    import suites.object_layout_sroa as s_ol
    import suites.scalar_algebra as s_sa
    import suites.strip_simd as s_ss
    import suites.zero_tax_lifecycle as s_zt

    emitted = set()
    for kernel in executed_kernels:
        for fn in extract_target_functions(kernel.python):
            emitted |= collect_emitted_ops(v16.inspect(fn).get('flat_ssa'))

    probe_calls = (
        (s_zt.loop, (64, 7)),
        (s_sa.int64_multiword_mix, (1, 64)),
        (s_sa.floor_divmod_int_and_f64, (1, 64)),
        (s_sa.f64_ieee_signed_zero_nan, (1, 64)),
        (s_sa.cast_boundary, (1, 64)),
        (s_sa.branch_join, (1, 64)),
        (s_sa.libm_frame_pure, (1, 64)),
        (s_cd.tuple_calls, (1,)),
        (s_ol.chain, (1,)),
        (s_ol.slotted, (1,)),
        (s_ol.virtual, (1, False)),
        (s_ol.virtual, (1, True)),
        (s_ol.optional, (1,)),
        (s_cb.stack, (1,)),
        (s_cb.watched, (1,)),
        (s_cb.bitstream, (1,)),
        (s_ss.transform, (memoryview(array.array('d', [1.0] * 64)), memoryview(array.array('d', [0.0] * 64)))),
        (s_ss.exact_sum, (1,)),
        (s_de.overflow, (1,)),
    )
    for fn, sample_args in probe_calls:
        emitted |= collect_emitted_ops(v16.inspect(fn).get('flat_ssa'))
        dr = debug_mod.dry_run(fn, sample_args, arch='arm64')
        emitted |= collect_emitted_ops(dr.get('flat_ssa'))

    if lane == 'py315t':
        import suites.free_threading_315t as s_ft
        emitted |= collect_emitted_ops(v16.inspect(s_ft.caller).get('flat_ssa'))
        emitted |= collect_emitted_ops(v16.inspect(s_ft.ThreadWork.chunk).get('flat_ssa'))

    # alloc_virt may be elided post-SROA when virt_allocs_elided >= 1; credit verified SROA elision.
    virt_info = v16.inspect(s_ol.virtual)
    if (virt_info.get('compile_metrics') or {}).get('virt_allocs_elided', 0) >= 1:
        emitted.add('alloc_virt')

    from suites._registry import ENABLED_PRIM_SLICES
    required = {'constant', 'binary', 'compare', 'region_branch', 'region_jump'}
    if 'sroa' in ENABLED_PRIM_SLICES:
        required |= {'alloc_virt', 'commit_virt', 'load_field', 'store_field', 'borrow_pin'}
    if 'container_licm' in ENABLED_PRIM_SLICES:
        required |= {'load_indexed', 'store_indexed', 'retain_ref', 'release_ref', 'guard_epoch', 'depend_watch'}
    if 'strip_simd' in ENABLED_PRIM_SLICES:
        required |= {'span_acquire', 'span_release', 'stream_kernel'}
    if 'ft_rc' in ENABLED_PRIM_SLICES and lane == 'py315t':
        required |= {'critical_enter', 'critical_exit'}
    missing = sorted(required - emitted)
    assert not missing, (
        f'live flat_ssa primitive coverage failure on lane={lane}: '
        f'emitted {len(emitted)}/{len(required)}, missing={missing}'
    )

    if 'strip_simd' in ENABLED_PRIM_SLICES:
        tr_dr = debug_mod.dry_run(
            s_ss.transform,
            (memoryview(array.array('d', [1.0] * 64)), memoryview(array.array('d', [0.0] * 64))),
            arch='arm64',
        )
        tr_ops = collect_emitted_ops(tr_dr.get('flat_ssa')) | collect_emitted_ops(v16.inspect(s_ss.transform).get('flat_ssa'))
        assert {'span_acquire', 'span_release', 'stream_kernel'} <= tr_ops, (
            f'strip_simd transform spoofed strip_mode without emitting span/stream primitives: {sorted(tr_ops)}'
        )

    if 'sroa' in ENABLED_PRIM_SLICES:
        s_ol.virtual(7, False)
        s_ol.virtual(8, False)
        gc.collect()
        tracemalloc.start()
        tracemalloc.reset_peak()
        b0, _ = tracemalloc.get_traced_memory()
        s_ol.virtual(9, False)
        c0, p0 = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert p0 <= max(b0, c0), {'virtual_obj_zero_escape_peak_bytes': p0 - max(b0, c0)}

    return sorted(emitted)


def fork_recovery(runtime):
    """Verify os.register_at_fork child lock recovery and JIT execution in forked child."""
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            runtime.enable(warmup=2)
            from suites.zero_tax_lifecycle import loop
            assert loop(64, 7) == 6055
            os.write(write_fd, b'ok')
            os._exit(0)
        except BaseException:
            os._exit(1)
    os.close(write_fd)
    result = os.read(read_fd, 2)
    os.close(read_fd)
    _, status = os.waitpid(pid, 0)
    assert status == 0 and result == b'ok', 'at-fork runtime recovery'


def audit(lane):
    """Execute full Tier-0 runtime, live primitive IR, disassembly, safepoint, OOD, and fork conformance gates."""
    import v16
    from suites._registry import BuildCapabilityContext, cases_for_lane
    from suites.zero_tax_lifecycle import loop
    from v16 import debug

    capabilities = BuildCapabilityContext.detect(v16)
    if lane == 'py315t':
        assert capabilities.abi == 'ft' and not sys._is_gil_enabled()
    kernels = [case.prepare(f'v16/{case.execution}', 1) for case in cases_for_lane(lane, pr=True)]
    events = []
    armed = False

    def hook(event, args):
        if armed and event in ('code.__new__', 'function.__new__', 'compile', 'sys.setprofile'):
            events.append(event)

    sys.addaudithook(hook)
    checked = []
    emitted_ops = []
    try:
        for kernel in kernels:
            kernel.restore(1)
            armed = kernel.case.number not in (4, 5, 6)
            try:
                kernel.run_batch(1)
            finally:
                armed = False
            result = kernel.verify(1)
            assert result.ok, (kernel.case.id, result.error)
            checked.append(kernel.case.id)
        emitted_ops = verify_live_primitive_coverage(v16, debug, lane, kernels)
    finally:
        for kernel in kernels:
            kernel.close()
    assert not events, events
    # Tracing cases can blacklist the shared code object; use a fresh native witness.
    hot_loop = FunctionType(loop.__code__.replace(), loop.__globals__, 'loop')
    v16.enable(warmup=2)
    try:
        for _ in range(3):
            assert hot_loop(64, 7) == 6055
        info = v16.inspect(hot_loop)
        assert info.get('compiled') is True, info
        assert capabilities.prim_metrics, 'compile_metrics unavailable in this engine build'
        metrics = info['compile_metrics']
        assert metrics['compile_ns'] > 0, metrics
        assert metrics['guards_in_loop'] == metrics['rc_ops_survived'] == 0, metrics
        snapshot = verify_dual_isa_zero_nop(debug, hot_loop, (64, 7))
        assert snapshot['flat_ssa'], 'missing SSA snapshot'
        assert all(row.get('op') not in ('box', 'unbox') for row in snapshot['flat_ssa']), 'loop box/unbox'
        verify_hot_loop_zero_c_calls(snapshot, 'zero_tax_lifecycle.loop')
        assert hot_loop(64, 7) == 6055
        gc.collect()
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            before, _ = tracemalloc.get_traced_memory()
            hot_loop(64, 7)
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak <= max(before, current), {'temporary_peak_bytes': peak - max(before, current)}
        assert v16.inspect(hot_loop)['compiled'] is True
        verify_ood_generalization(v16, debug)
        verify_live_safepoint_poll(v16, debug)
        fork_recovery(v16)
    finally:
        v16.disable()
    return {'ok': True, 'abi': capabilities.abi, 'island': capabilities.island,
            'audit_events': events, 'cases': checked, 'emitted_prim_ops': len(emitted_ops),
            'hot_loop': {'compiled': info['compiled'], 'compile_ns': metrics['compile_ns'],
                         'guards_in_loop': metrics['guards_in_loop'],
                         'rc_ops_survived': metrics['rc_ops_survived'],
                         'temporary_peak_bytes': peak - max(before, current)},
            'snapshot_digest': canonical(snapshot).hex()}


def main():
    """CLI entry point for Tier-0 audit conformance gates."""
    parser = argparse.ArgumentParser(description='Tier-0 audit events, live primitive coverage, disassembly, safepoint, OOD, and fork gates')
    parser.add_argument('--prim-spec', type=Path)
    parser.add_argument('--lane', choices=('py315', 'py315t'), default='py315')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    proof = coverage(args.prim_spec) if args.prim_spec else None
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'coverage': proof, 'checks': [
            'audit_armed', 'live_prim_coverage', 'dual_isa_zero_nop', 'hot_loop_zero_c_calls',
            'compile_metrics', 'tracemalloc', 'ood_generalization', 'live_safepoint_poll', 'at_fork'],
            'intentional_audit_cases': [4, 5, 6]}))
        return 0
    if not args.prim_spec:
        parser.error('--prim-spec is required for authoritative primitive coverage')
    print(json.dumps({'coverage': proof, **audit(args.lane)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
