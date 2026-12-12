# SPDX-License-Identifier: MIT
import argparse
import json
import math
from pathlib import Path
import statistics

from zero_tax_veto import summarize


def verify(bundle):
    manifest = json.loads((bundle / 'manifest.json').read_text())
    records = [json.loads(line) for line in (bundle / 'samples.jsonl').read_text().splitlines() if line.strip()]
    operations = {op['id']: op for op in manifest['operations']}
    pairs = {}
    for record in records:
        if record['kind'] == 'pair':
            assert record['verified'] is True
            pairs.setdefault(record['case_id'], []).append(record)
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
    parser = argparse.ArgumentParser(description='Foundry paired RunBundle CI99, code-size and same-ABI scaling gates')
    parser.add_argument('bundles', type=Path, nargs='*')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'latency_ci99_low_max': 1.035,
                          'throughput_ci99_low_max': 1 / 0.965, 'hot_code_growth_max': 0.15,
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
