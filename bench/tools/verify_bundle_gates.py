# SPDX-License-Identifier: MIT
"""Foundry paired RunBundle CI99, hot-code size, CPython floor, GIL metadata, and noise gates."""

import argparse
import json
import math
import statistics
from pathlib import Path

from zero_tax_veto import summarize

SPEED_FLOOR_EXCLUDED_OPS = frozenset({'zero_tax_lifecycle', 'deopt_exceptions'})
CPYTHON_SLOWDOWN_MAX = 1.10
MAX_CI99_REL_WIDTH = 0.10


def _to_gil_bool(val):
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(int(val))
    return None


def _resolve_gil_enabled(manifest, samples):
    for container in (manifest, manifest.get('metadata') if isinstance(manifest.get('metadata'), dict) else {}):
        if 'gil_enabled' in container:
            parsed = _to_gil_bool(container['gil_enabled'])
            if parsed is None:
                return None, f'invalid manifest gil_enabled metadata: {container["gil_enabled"]!r}'
            return parsed, None
    seen = set()
    for r in samples:
        curr_aux = r.get('current_aux')
        if not isinstance(curr_aux, dict) or 'gil_enabled' not in curr_aux:
            return None, 'missing gil_enabled metadata in manifest and sample current_aux'
        parsed = _to_gil_bool(curr_aux['gil_enabled'])
        if parsed is None:
            return None, f'invalid current_aux gil_enabled value: {curr_aux["gil_enabled"]!r}'
        seen.add(parsed)
    if len(seen) != 1:
        return None, f'inconsistent gil_enabled values across samples: {sorted(seen)}'
    return next(iter(seen)), None


def extract_reference_ns(samples):
    """Extract stock CPython reference latency samples recorded in paired rows."""
    refs = []
    for r in samples:
        for key in ('reference_ns', 'cpython_ns'):
            val = r.get(key)
            if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                refs.append(float(val))
                break
    return refs


def _extract_hot_code_bytes(samples, aux_key):
    vals = []
    for r in samples:
        aux = r.get(aux_key)
        if not isinstance(aux, dict) or 'hot_code_bytes' not in aux:
            return None
        val = aux['hot_code_bytes']
        if not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
            return None
        vals.append(float(val))
    return vals


def verify(bundle):
    """Verify paired RunBundle fail-closed on CI99 regression, noise, hot_code_bytes, GIL, and CPython floor."""
    manifest = json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))
    records = [json.loads(line) for line in (bundle / 'samples.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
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
    all_pair_samples = [r for grp in pairs.values() for r in grp]
    gil_enabled, gil_err = _resolve_gil_enabled(manifest, all_pair_samples)
    if gil_err is not None:
        failures.append(gil_err)
    for case_id, samples in pairs.items():
        assert len({r['pair'] for r in samples}) == len(samples), case_id
        ratios = [r['current_ns'] / r['baseline_ns'] for r in samples]
        summary = summarize(ratios)
        ci_rel_width = (summary['high'] - summary['low']) / summary['median']
        noisy = ci_rel_width > MAX_CI99_REL_WIDTH
        operation = case_id.split('/')[0]
        if operation == 'zero_tax_lifecycle':
            rows.append({'id': case_id, 'excluded_from_positive_geomean': True, 'ci_rel_width': ci_rel_width, 'noisy': noisy})
            continue
        if operation == 'free_threading_315t' and gil_enabled is not False:
            failures.append(f'{case_id}: free_threading_315t requires gil_enabled=False, got {gil_enabled!r}')
        limit = 1 / 0.965 if operations[operation]['primary_display'] == 'throughput' else 1.035
        if summary['low'] > limit:
            failures.append(f'{case_id}: CI99 low {summary["low"]:.4f} > {limit:.4f}')
        if noisy:
            failures.append(
                f'{case_id}: excessive CI99 noise width {ci_rel_width:.4f} > {MAX_CI99_REL_WIDTH:.4f} '
                f'(median={summary["median"]:.4f}, ci99=[{summary["low"]:.4f}, {summary["high"]:.4f}])'
            )
        base_vals = _extract_hot_code_bytes(samples, 'baseline_aux')
        curr_vals = _extract_hot_code_bytes(samples, 'current_aux')
        if base_vals is None or curr_vals is None:
            failures.append(f'{case_id}: missing hot_code_bytes in baseline_aux/current_aux')
        else:
            baseline = statistics.median(base_vals)
            current = statistics.median(curr_vals)
            if baseline > 0 and current > baseline * 1.15:
                failures.append(f'{case_id}: hot_code_bytes {current} > {baseline} * 1.15')
        if operation not in SPEED_FLOOR_EXCLUDED_OPS:
            cpython_refs = extract_reference_ns(samples) or ref_by_case.get(case_id, [])
            if not cpython_refs:
                failures.append(f'{case_id}: missing stock cpython reference rows')
            else:
                curr_med = statistics.median(r['current_ns'] for r in samples)
                cpy_med = statistics.median(cpython_refs)
                if cpy_med > 0 and curr_med > cpy_med * CPYTHON_SLOWDOWN_MAX:
                    failures.append(
                        f'{case_id}: slower than stock cpython floor ({curr_med:.1f}ns > {cpy_med:.1f}ns * {CPYTHON_SLOWDOWN_MAX})'
                    )
        positive.append(summary['median'])
        rows.append({'id': case_id, **summary, 'limit': limit, 'ci_rel_width': ci_rel_width, 'noisy': noisy})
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
    return {
        'ok': not failures,
        'gil_enabled': gil_enabled,
        'cases': rows,
        'failures': failures,
        'positive_geomean_speedup': math.exp(-statistics.mean(map(math.log, positive))),
    }


def main():
    """CLI entry point for Foundry RunBundle verification gates."""
    parser = argparse.ArgumentParser(description='Foundry paired RunBundle CI99, noise, code-size, GIL, CPython floor and 3.15t scaling gates')
    parser.add_argument('bundles', type=Path, nargs='*')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps({
            'dry_run': True,
            'latency_ci99_low_max': 1.035,
            'throughput_ci99_low_max': 1 / 0.965,
            'max_ci99_rel_width': MAX_CI99_REL_WIDTH,
            'hot_code_growth_max': 0.15,
            'cpython_slowdown_max': CPYTHON_SLOWDOWN_MAX,
            'require_hot_code_bytes': True,
            'require_cpython_refs': True,
            'require_gil_enabled': True,
            'scaling_min': {'ft_thread_owned_elision': 3.4, 'ft_shared_readonly_ic': 3.3},
            'excluded_operation': 'zero_tax_lifecycle',
        }))
        return 0
    if not args.bundles:
        parser.error('supply paired RunBundle directories')
    results = [verify(bundle) for bundle in args.bundles]
    print(json.dumps({'ok': all(result['ok'] for result in results), 'bundles': results}))
    return 0 if all(result['ok'] for result in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
