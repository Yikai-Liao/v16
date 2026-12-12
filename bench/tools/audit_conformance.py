# SPDX-License-Identifier: MIT
import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import tracemalloc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from suites._registry import CASES, PRIM_OBLIGATION_MAP, PRIM_OPS, VAL_REPS, canonical


def coverage(prim_spec):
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


def fork_recovery(runtime):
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
    import v16
    from v16 import debug
    from suites._registry import BuildCapabilityContext, cases_for_lane
    from suites.zero_tax_lifecycle import loop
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
    finally:
        for kernel in kernels:
            kernel.close()
    assert not events, events
    snapshot = debug.snapshot(loop, (64, 7))
    assert snapshot['ok'], snapshot['error']
    assert snapshot['flat_ssa'], 'missing SSA snapshot'
    assert all(row.get('op') not in ('box', 'unbox') for row in snapshot['flat_ssa']), 'loop box/unbox'
    assert capabilities.prim_metrics, 'compile_metrics unavailable in this engine build'
    metrics = v16.inspect(loop)['compile_metrics']
    assert metrics['guards_in_loop'] == metrics['rc_ops_survived'] == 0
    loop(64, 7)
    gc.collect()
    tracemalloc.start()
    tracemalloc.reset_peak()
    before, _ = tracemalloc.get_traced_memory()
    loop(64, 7)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak <= max(before, current), {'temporary_peak_bytes': peak - max(before, current)}
    fork_recovery(v16)
    return {'ok': True, 'abi': capabilities.abi, 'island': capabilities.island,
            'audit_events': events, 'cases': checked, 'snapshot_digest': canonical(snapshot).hex()}

def main():
    parser = argparse.ArgumentParser(description='Tier-0 audit events, primitive coverage, metrics, allocation, snapshot and fork gates')
    parser.add_argument('--prim-spec', type=Path)
    parser.add_argument('--lane', choices=('py315', 'py315t'), default='py315')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    proof = coverage(args.prim_spec) if args.prim_spec else None
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'coverage': proof, 'checks': [
            'audit_armed', 'compile_metrics', 'tracemalloc', 'snapshot', 'at_fork'],
            'intentional_audit_cases': [4, 5, 6]}))
        return 0
    if not args.prim_spec:
        parser.error('--prim-spec is required for authoritative primitive coverage')
    print(json.dumps({'coverage': proof, **audit(args.lane)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
