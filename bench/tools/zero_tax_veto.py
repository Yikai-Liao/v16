# SPDX-License-Identifier: MIT
"""31 same-core AB/BA cold-path pairs with exact binomial CI99 veto."""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

REQUIRED_ZERO_TAX_KEYS = (
    'compiled_fns',
    'compiled_functions',
    'tracked_functions',
    'fn_meta_allocs',
    'unit_allocs',
)


def summarize(ratios):
    """Compute median and exact two-sided ~99% binomial confidence interval bounds."""
    if len(ratios) < 10 or any(not math.isfinite(x) or x <= 0 for x in ratios):
        raise ValueError('expected at least 10 positive finite paired ratios')
    values = sorted(ratios)
    n = len(values)
    k = 0
    if n <= 500:
        probability = tail = 2 ** -n
        while k + 1 < n / 2:
            following = probability * (n - k) / (k + 1)
            if 2 * (tail + following) > 0.01:
                break
            probability = following
            tail += following
            k += 1
    else:
        k = max(0, math.floor(n / 2 - 2.5758293 * math.sqrt(n) / 2) - 1)
    return {'median': statistics.median(values), 'low': values[k], 'high': values[n - k - 1]}


def measure(workload, enabled, batch, cpu):
    """Measure one cold-path batch while forbidding lazy compilation before or during timing."""
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
    import types
    import v16
    from suites.zero_tax_lifecycle import kw_chain, short_chain
    fn = {'uncompiled_leaf_exact': short_chain, 'uncompiled_kw_defaults': kw_chain}[workload]
    if enabled:
        v16.enable(warmup=2)
    else:
        v16.disable()
    if enabled:
        # Gate (a): a genuinely cold single-call function (calls < warmup) must incur zero compilation from call #0.
        cold_fn = types.FunctionType((lambda x: x + 1).__code__.replace(), {})
        cold_before = v16.stats()
        assert cold_fn(41) == 42
        cold_after = v16.stats()
        for key in REQUIRED_ZERO_TAX_KEYS:
            if key not in cold_before:
                raise KeyError(f'zero_tax_veto missing required pre-call stats key: {key!r}')
            if key not in cold_after:
                raise KeyError(f'zero_tax_veto missing required post-call stats key: {key!r}')
            assert cold_after[key] == cold_before[key], ('cold_single_call', key, cold_before[key], cold_after[key])
        cold_info = v16.inspect(cold_fn)
        assert cold_info['compiled'] is False and cold_info['native_ok_returns'] == 0, cold_info
        assert cold_info['stock_fallbacks'] == 0, cold_info
    before = v16.stats()
    fn(1)
    after_warm = v16.stats()
    start = time.perf_counter_ns()
    for i in range(batch):
        result = fn(i + 1)
    elapsed = time.perf_counter_ns() - start
    after = v16.stats()
    if enabled:
        info = v16.inspect(fn)
        assert info['compiled'] is False and info['native_ok_returns'] == 0, (workload, info)
        assert info['vectorcall_bound'] is False, (workload, info)
        # Gate (b): kw_chain forbids any compilation from call #0; short_chain legitimately warms inner LEAVES
        # during fn(1), so enforce zero compilation across the entire timed batch and zero target compilation.
        check_before = before if workload == 'uncompiled_kw_defaults' else after_warm
        for key in REQUIRED_ZERO_TAX_KEYS:
            if key not in check_before:
                raise KeyError(f'zero_tax_veto missing required pre-call stats key: {key!r}')
            if key not in after:
                raise KeyError(f'zero_tax_veto missing required post-call stats key: {key!r}')
            assert after[key] == check_before[key], (workload, key, check_before[key], after[key])
        # Verify zero repeated stock_fallbacks after the single rejected warmup attempt.
        assert info['stock_fallbacks'] <= 1, (workload, info)
    return {'ns': elapsed / batch, 'result': result}


def main():
    """CLI entry point for 31-pair zero-tax cold-path regression gate."""
    parser = argparse.ArgumentParser(description='31 same-core AB/BA cold-path pairs; exact binomial CI99 veto')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--cpu', type=int)
    parser.add_argument('--batch', type=int, default=1000)
    parser.add_argument('--sample', choices=('uncompiled_leaf_exact', 'uncompiled_kw_defaults'), help=argparse.SUPPRESS)
    parser.add_argument('--enabled', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive')
    if args.sample:
        print(json.dumps(measure(args.sample, args.enabled, args.batch, args.cpu)))
        return 0
    if args.dry_run:
        print(json.dumps({
            'dry_run': True,
            'pairs': 31,
            'order': 'AB/BA',
            'median_max': 1.005,
            'ci99_high_max': 1.015,
            'required_stats_keys': list(REQUIRED_ZERO_TAX_KEYS),
            'excluded_from_positive_geomean': True,
        }))
        return 0
    if not hasattr(os, 'sched_setaffinity'):
        parser.error('same-core timing requires sched_setaffinity')
    cpu = args.cpu if args.cpu is not None else min(os.sched_getaffinity(0))
    rows = []
    for workload in ('uncompiled_leaf_exact', 'uncompiled_kw_defaults'):
        ratios = []
        for pair in range(31):
            samples = {}
            for enabled in ((False, True) if pair % 2 == 0 else (True, False)):
                command = [sys.executable, str(Path(__file__).resolve()), '--sample', workload,
                           '--batch', str(args.batch), '--cpu', str(cpu)]
                if enabled:
                    command.append('--enabled')
                samples[enabled] = json.loads(subprocess.check_output(command, text=True))
            assert samples[False]['result'] == samples[True]['result']
            ratios.append(samples[True]['ns'] / samples[False]['ns'])
        row = {'workload': workload, **summarize(ratios), 'ratios': ratios}
        row['ok'] = row['median'] <= 1.005 and row['high'] <= 1.015
        rows.append(row)
    print(json.dumps({'ok': all(row['ok'] for row in rows), 'cpu': cpu, 'cases': rows}))
    return 0 if all(row['ok'] for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
