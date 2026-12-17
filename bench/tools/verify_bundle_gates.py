# SPDX-License-Identifier: MIT
import argparse
import json
import math
import statistics
from pathlib import Path

from zero_tax_veto import summarize

SPEED_FLOOR_EXCLUDED_OPS = frozenset({'zero_tax_lifecycle', 'deopt_exceptions'})
CPYTHON_SLOWDOWN_MAX = 1.10


def extract_reference_ns(samples):
    """Extract stock CPython reference latency samples when recorded in a RunBundle."""
    refs = []
    for r in samples:
        for key in ('reference_ns', 'cpython_ns'):
            val = r.get(key)
            if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                refs.append(float(val))
                break
    return refs


def verify(bundle):
    """Verify paired RunBundle CI99 regression, hot-code size, 3.15t scaling, and CPython speed floor gates."""
    manifest = json.loads((bundle / 'manifest.json').read_text())
    records = [json.loads(line) for line in (bundle / 'samples.jsonl').read_text().splitlines() if line.strip()]
    operations = {op['id']: op for op in manifest['operations']}
    pairs = {}
    ref_by_case = {}
    for record in records:
        if record['kind'] == 'pair':
            assert record['verified'] is True
            pairs.setdefault(record['case_id'], []).append(record)
        elif record.get('implementation') == 'cpython' or str(record.get('column', '')).startswith('cpython/'):
            ns = record.get('ns_per_call', record.get('elapsed_ns'))
            if isinstance(ns, (int, float)) and math.isfinite(ns) and ns > 0:
                ref_by_case.setdefault(record['case_id'], []).append(float(ns))
    assert set(pairs) == {case['id'] for case in manifest['cases']}, 'incomplete paired bundle'
    rows, positive, failures = [], [], []
    for case_id, samples in pairs.items():
        assert len({r['pair'] for r in samples}) == len(samples), case_id
        ratios = [r['current_ns'] / r['baseline_ns'] for r in samples]
        summary = summarize(ratios)
        operation = case_id.split('/')[0]
        if operation == 'zero_tax_lifecycle':
            rows.append({'id': case_id, 'excluded_from_positive_geomean': True})
            continue
        limit = 1 / 0.965 if operations[operation]['primary_display'] == 'throughput' else 1.035
        if summary['low'] > limit:
            failures.append(f'{case_id}: CI99 low {summary["low"]} > {limit}')
        base_vals = [r.get('baseline_aux', {}).get('hot_code_bytes', r.get('baseline_aux', {}).get('total_code_bytes')) for r in samples]
        curr_vals = [r.get('current_aux', {}).get('hot_code_bytes', r.get('current_aux', {}).get('total_code_bytes')) for r in samples]
        if all(v is not None for v in base_vals) and all(v is not None for v in curr_vals):
            baseline = statistics.median(base_vals)
            current = statistics.median(curr_vals)
            if baseline > 0 and current > baseline * 1.15:
                failures.append(f'{case_id}: hot_code_bytes {current} > {baseline} * 1.15')
        if operation not in SPEED_FLOOR_EXCLUDED_OPS:
            cpython_refs = extract_reference_ns(samples) or ref_by_case.get(case_id, [])
            if cpython_refs:
                curr_med = statistics.median(r['current_ns'] for r in samples)
                cpy_med = statistics.median(cpython_refs)
                if cpy_med > 0 and curr_med > cpy_med * CPYTHON_SLOWDOWN_MAX:
                    failures.append(
                        f'{case_id}: slower than stock cpython floor ({curr_med:.1f}ns > {cpy_med:.1f}ns * {CPYTHON_SLOWDOWN_MAX})'
                    )
        positive.append(summary['median'])
        rows.append({'id': case_id, **summary, 'limit': limit})
    for workload, minimum in (('ft_thread_owned_elision', 3.4), ('ft_shared_readonly_ic', 3.3)):
        prefix = f'free_threading_315t/{workload}/ft_core'
        serial, threaded = prefix + '@serial', prefix + '@t4'
        if serial in pairs and threaded in pairs:
            serial_ns = statistics.median(r['current_ns'] for r in pairs[serial])
            threaded_ns = statistics.median(r['current_ns'] for r in pairs[threaded])
            if serial_ns / threaded_ns < minimum:
                failures.append(f'{prefix}: scaling {serial_ns / threaded_ns} < {minimum}')
        elif serial in pairs or threaded in pairs:
            failures.append(f'{prefix}: incomplete scaling pair ({serial in pairs=}, {threaded in pairs=})')
    assert positive, 'no positive performance cases'
    return {'ok': not failures, 'cases': rows, 'failures': failures,
            'positive_geomean_speedup': math.exp(-statistics.mean(map(math.log, positive)))}


def main():
    """CLI entry point for Foundry RunBundle verification gates."""
    parser = argparse.ArgumentParser(description='Foundry paired RunBundle CI99, code-size, CPython floor and 3.15t scaling gates')
    parser.add_argument('bundles', type=Path, nargs='*')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'latency_ci99_low_max': 1.035,
                          'throughput_ci99_low_max': 1 / 0.965, 'hot_code_growth_max': 0.15,
                          'cpython_slowdown_max': CPYTHON_SLOWDOWN_MAX,
                          'scaling_min': {'ft_thread_owned_elision': 3.4, 'ft_shared_readonly_ic': 3.3},
                          'excluded_operation': 'zero_tax_lifecycle'}))
        return 0
    if not args.bundles:
        parser.error('supply paired RunBundle directories')
    results = [verify(bundle) for bundle in args.bundles]
    print(json.dumps({'ok': all(result['ok'] for result in results), 'bundles': results}))
    return 0 if all(result['ok'] for result in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
