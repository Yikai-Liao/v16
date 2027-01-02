# SPDX-License-Identifier: MIT
"""Gate 5: Honest 3-tier speedup leaderboard vs stock CPython (never drops uncompiled cases).

Interface contract:
  - Compares `v16.disabled()` (stock CPython) vs `v16.enable(warmup=2)` across:
      * Tier 1: Scalar/Math (`scalar_algebra`)
      * Tier 2: Core Python (`callable_dispatch`, `object_layout_sroa`, `container_bytes_str`,
        `strip_simd`, `deopt_exceptions`)
      * Tier 3: Real-World Composites (`canonical_suites`, `realworld_composites`)
  - In report v2, `truly_native`, `native_count` and `native_pct` require a nonempty target
    set and a clean `inspect(fn)` witness for EVERY target in the measured interval.
    `partial_native` records positive native deltas without a complete witness set, even
    after invalidation. `mixed_native` is the subset with observed fallbacks or deopts.
    Neither clean targets nor counters alone establish coverage of every call.
  - The v1 aggregate is now `legacy_participation_count`: any compiled target, positive
    summed native returns and zero summed fallbacks/deopts. Only this historical measure
    is compared to `min_native_count`; it does not establish full target coverage.
  - Computes every tier's geometric mean speedup across ALL cases in the tier, including
    uncompiled and fallback cases at their real measured ~1.0x (or slower) wall-clock ratio.
  - Supports `--check-ratchet [bench/ratchet.json]` and `--ratchet-mode {strict,refactor}`:
      * `strict` fails on any legacy participation or `geomean_speedup` regression.
      * `refactor` warns on speedup dips but still enforces correctness and participation.
"""

from __future__ import annotations

import argparse
import dis
import gc
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from suites._registry import (
    CASES,
    REQUIRED_INSPECT_COUNTER_KEYS,
    canonical,
    extract_target_functions,
)

REPORT_SCHEMA = "v16.honest_leaderboard.v2"
PARTICIPATION_METRIC = "legacy_participation_count"

TIERS: tuple[tuple[str, frozenset[str]], ...] = (
    ("tier1_scalar_math", frozenset({"scalar_algebra"})),
    (
        "tier2_core_python",
        frozenset({
            "callable_dispatch",
            "object_layout_sroa",
            "container_bytes_str",
            "strip_simd",
            "deopt_exceptions",
        }),
    ),
    (
        "tier3_realworld_composites",
        frozenset({"canonical_suites", "realworld_composites"}),
    ),
)


def is_truly_native(
    *,
    compiled: bool,
    native_ok_returns: int,
    stock_fallbacks: int,
    deopt_exits: int,
) -> bool:
    """Return True iff the target ran natively with zero steady-state fallbacks or deopts."""
    return (
        bool(compiled)
        and int(native_ok_returns) > 0
        and int(stock_fallbacks) == 0
        and int(deopt_exits) == 0
    )


def _snapshot_targets(v16: Any, targets: list[Any]) -> list[dict[str, Any]]:
    snaps = []
    for fn in targets:
        info = v16.inspect(fn)
        for key in REQUIRED_INSPECT_COUNTER_KEYS:
            if key not in info:
                raise KeyError(f"v16.inspect({fn.__qualname__}) missing required key {key!r}")
        snaps.append({
            "compiled": bool(info["compiled"]),
            "native_ok_returns": int(info["native_ok_returns"]),
            "stock_fallbacks": int(info["stock_fallbacks"]),
            "deopt_exits": int(info["deopt_exits"]),
        })
    return snaps


def _target_coverage(
    targets: list[Any],
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> dict[str, Any]:
    """Classify measured deltas per function before aggregating them for the v1 gate."""
    counters = ("native_ok_returns", "stock_fallbacks", "deopt_exits")
    evidence = []
    for fn, prev, curr in zip(targets, before, after, strict=True):
        delta = {key: curr[key] - prev[key] for key in counters}
        evidence.append({
            "qualname": fn.__qualname__,
            "compiled": curr["compiled"],
            **delta,
            "truly_native": is_truly_native(compiled=curr["compiled"], **delta),
        })

    # Preserve v1's per-counter clamp for the gate, not for individual witnesses:
    # a counter reset cannot establish zero fallbacks or deopts.
    totals = {key: sum(max(0, item[key]) for item in evidence) for key in counters}
    compiled = any(item["compiled"] for item in evidence)
    native_targets = sum(item["truly_native"] for item in evidence)
    full = bool(evidence) and native_targets == len(evidence)
    # A unit can be invalidated after returning natively but before the final snapshot.
    partial = not full and totals["native_ok_returns"] > 0
    return {
        "compiled": compiled,
        **totals,
        "targets": evidence,
        "target_count": len(evidence),
        "native_target_count": native_targets,
        "truly_native": full,
        "partial_native": partial,
        "mixed_native": partial and (totals["stock_fallbacks"] > 0 or totals["deopt_exits"] > 0),
        "legacy_participation": is_truly_native(compiled=compiled, **totals),
    }


_FRAME_BOILERPLATE_OPS = frozenset({
    "CACHE", "COPY", "END_FOR", "EXTENDED_ARG", "GET_ITER", "JUMP_BACKWARD",
    "JUMP_BACKWARD_NO_INTERRUPT", "JUMP_FORWARD", "LOAD_COMMON_CONSTANT", "LOAD_CONST",
    "LOAD_FAST", "LOAD_FAST_AND_CLEAR", "LOAD_FAST_BORROW",
    "LOAD_FAST_BORROW_LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_FAST_LOAD_FAST",
    "LOAD_GLOBAL", "LOAD_SMALL_INT", "NOP", "NOT_TAKEN", "POP_ITER",
    "POP_JUMP_IF_FALSE", "POP_JUMP_IF_NONE", "POP_JUMP_IF_NOT_NONE",
    "POP_JUMP_IF_TRUE", "POP_TOP", "PUSH_NULL", "RESUME", "RETURN_CONST",
    "RETURN_VALUE", "STORE_FAST", "STORE_FAST_LOAD_FAST", "STORE_FAST_STORE_FAST",
    "SWAP", "TO_BOOL", "BINARY_OP", "COMPARE_OP", "CALL",
    "UNARY_NEGATIVE", "UNARY_INVERT", "UNARY_NOT",
})


def _extract_blockers(targets: list[Any], evidence: list[dict[str, Any]]) -> list[str]:
    """Collect shared non-scalar CPython bytecode opcodes from non-native target functions."""
    found: set[str] = set()
    for fn, ev in zip(targets, evidence, strict=True):
        if ev["truly_native"]:
            continue
        code = getattr(fn, "__code__", None)
        if code is None:
            continue
        for ins in dis.get_instructions(code):
            if ins.opname == "BINARY_OP" and ins.argrepr == "[]":
                found.add("BINARY_OP[[]]")
            elif ins.opname not in _FRAME_BOILERPLATE_OPS:
                found.add(ins.opname)
    return sorted(found)


def _case_repro_cmd(case_id: str, seed: int, repeats: int) -> str:
    return (
        f"uv run --no-sync python bench/tools/honest_leaderboard.py "
        f"--case {case_id} --seed {seed} --repeats {repeats}"
    )


def _build_tail_and_attribution(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build worst-5 tail slowdowns, top-5 missed stock-time holes, and blocker clusters."""
    worst_5 = [
        {
            "id": r["id"],
            "speedup": r["speedup"],
            "cpython_ns": r["cpython_ns"],
            "v16_ns": r["v16_ns"],
            "truly_native": r["truly_native"],
            "repro": r["repro"],
        }
        for r in sorted(all_rows, key=lambda r: (r["speedup"], r["id"]))[:5]
    ]
    missed = [r for r in all_rows if not r["truly_native"]]
    top_5_missed = [
        {
            "id": r["id"],
            "cpython_ns": r["cpython_ns"],
            "v16_ns": r["v16_ns"],
            "speedup": r["speedup"],
            "native_target_count": r["native_target_count"],
            "target_count": r["target_count"],
            "blockers": r["blockers"],
            "repro": r["repro"],
        }
        for r in sorted(missed, key=lambda r: (-r["cpython_ns"], r["id"]))[:5]
    ]
    by_blocker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in missed:
        labels = r["blockers"] or ["(no-extra-opcode-blocker)"]
        for b in labels:
            by_blocker[b].append(r)
    clusters = [
        {
            "blocker": blocker,
            "case_count": len(rows),
            "total_cpython_ns": round(sum(r["cpython_ns"] for r in rows), 2),
            "cases": sorted(r["id"] for r in rows),
        }
        for blocker, rows in by_blocker.items()
    ]
    clusters.sort(key=lambda c: (-c["total_cpython_ns"], -c["case_count"], c["blocker"]))
    return {
        "worst_5_slowdowns": worst_5,
        "top_5_missed_stock_time": top_5_missed,
        "blocker_clusters": clusters[:8],
    }


def _measure_case(v16: Any, case: Any, seed: int, repeats: int | None, quick: bool) -> dict[str, Any]:
    module = __import__(f"suites.{case.operation}", fromlist=["*"])
    fn = module.prepare(case, seed)
    targets = extract_target_functions(fn, module=module, case=case)

    # Calibrate repeat count cleanly under stock CPython so quick mode stays <10s total.
    with v16.disabled():
        probe_out = fn(0)
        t0 = time.perf_counter_ns()
        fn(1)
        single_ns = max(1, time.perf_counter_ns() - t0)
    if repeats is not None:
        n_rep = repeats
    elif quick:
        budget_ns = 8_000_000  # 8 ms per arm per case keeps ~50 cases well under 10s
        n_rep = max(2, min(200, budget_ns // single_ns))
    else:
        budget_ns = 40_000_000
        n_rep = max(5, min(1000, budget_ns // single_ns))

    gc.collect()
    with v16.disabled():
        t0 = time.perf_counter_ns()
        cpy_last = None
        for idx in range(n_rep):
            cpy_last = fn(10 + idx)
        cpython_ns = max(1, time.perf_counter_ns() - t0) / n_rep

    # Warm up and run V16 arm on identical sequence inputs.
    v16.enable(warmup=2)
    for seq in (-2, -1, 0):
        fn(seq)
    before = _snapshot_targets(v16, targets)
    gc.collect()
    t0 = time.perf_counter_ns()
    v16_last = None
    for idx in range(n_rep):
        v16_last = fn(10 + idx)
    v16_ns = max(1, time.perf_counter_ns() - t0) / n_rep
    after = _snapshot_targets(v16, targets)

    if canonical(v16_last) != canonical(cpy_last):
        raise AssertionError(f"honest_leaderboard parity mismatch on {case.id}")
    _ = probe_out

    speedup = cpython_ns / v16_ns
    cov = _target_coverage(targets, before, after)
    return {
        "id": case.id,
        "operation": case.operation,
        "repeats": n_rep,
        **cov,
        "blockers": _extract_blockers(targets, cov["targets"]),
        "repro": _case_repro_cmd(case.id, seed, n_rep),
        "cpython_ns": round(cpython_ns, 2),
        "v16_ns": round(v16_ns, 2),
        "speedup": round(speedup, 4),
    }


def _geomean(values: list[float]) -> float:
    return math.exp(statistics.mean(math.log(max(1e-9, v)) for v in values))


def _coverage_counts(rows: list[dict[str, Any]]) -> dict[str, int | float]:
    native = sum(row["truly_native"] for row in rows)
    return {
        "native_count": native,
        "native_pct": round(100.0 * native / len(rows), 2) if rows else 0.0,
        "partial_native_count": sum(row["partial_native"] for row in rows),
        "mixed_native_count": sum(row["mixed_native"] for row in rows),
        PARTICIPATION_METRIC: sum(row["legacy_participation"] for row in rows),
    }


def run_leaderboard(
    *,
    quick: bool = False,
    seed: int = 42,
    repeats: int | None = None,
    case_id: str | None = None,
) -> dict[str, Any]:
    """Run honest 3-tier benchmark comparison and return structured report."""
    import v16

    if repeats is not None and (isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1):
        raise ValueError(f"repeats must be a positive int, got {repeats!r}")
    started = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    tier_summaries: list[dict[str, Any]] = []
    tier_ops = frozenset(op for _, ops in TIERS for op in ops)
    pr_serial = [
        c for c in CASES
        if c.lane == "py315" and c.pr and c.execution == "serial" and c.operation in tier_ops
    ]
    if case_id is not None:
        pr_serial = [c for c in pr_serial if c.id == case_id]
        if not pr_serial:
            raise ValueError(f"unknown tiered py315 serial PR case_id: {case_id!r}")
    try:
        for tier_name, ops in TIERS:
            tier_cases = [c for c in pr_serial if c.operation in ops]
            if case_id is not None and not tier_cases:
                continue
            rows = [_measure_case(v16, case, seed, repeats, quick) for case in tier_cases]
            all_rows.extend(rows)
            tier_summaries.append({
                "tier": tier_name,
                "cases": len(rows),
                "compiled_count": sum(1 for r in rows if r["compiled"]),
                **_coverage_counts(rows),
                "geomean_speedup": round(_geomean([r["speedup"] for r in rows]), 4) if rows else 1.0,
                "results": rows,
            })
    finally:
        v16.disable()
    if case_id is not None and len(all_rows) != 1:
        raise RuntimeError(f"expected 1 result for case_id={case_id!r}, got {len(all_rows)}")
    return {
        "schema": REPORT_SCHEMA,
        "quick": quick,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "total_cases": len(all_rows),
        **_coverage_counts(all_rows),
        "overall_geomean_speedup": round(_geomean([r["speedup"] for r in all_rows]), 4) if all_rows else 1.0,
        **_build_tail_and_attribution(all_rows),
        "tiers": tier_summaries,
    }


def _print_table(report: dict[str, Any]) -> None:
    def coverage(summary: dict[str, Any], cases: int) -> str:
        return (
            f"all_targets_witnessed={summary['native_count']}/{cases} ({summary['native_pct']:.1f}%) "
            f"partial={summary['partial_native_count']}/{cases} (mixed={summary['mixed_native_count']}) "
            f"legacy_participation={summary[PARTICIPATION_METRIC]}/{cases}"
        )

    print("Y=all declared targets witnessed, P=partial, M=partial with fallback/deopt, N=no native return.")
    print("Targets: clean/declared. These counters do not measure the fraction of all calls executed natively.")
    print("Ratchet min_native_count measures legacy aggregate participation, not full target coverage.")
    for tier in report["tiers"]:
        print(
            f"\n=== {tier['tier']} "
            f"(geomean={tier['geomean_speedup']:.3f}x, {coverage(tier, tier['cases'])}) ==="
        )
        print(
            f"{'case':58s} {'nat':3s} {'targets':>7s} {'nat_ok':>7s} {'fb':>5s} {'deopt':>5s} "
            f"{'cpy_ns':>10s} {'v16_ns':>10s} {'x':>7s}"
        )
        for r in tier["results"]:
            flag = "Y" if r["truly_native"] else "N"
            if r["partial_native"]:
                flag = "M" if r["mixed_native"] else "P"
            targets = f"{r['native_target_count']}/{r['target_count']}"
            print(
                f"{r['id']:58s} {flag:3s} {targets:>7s} "
                f"{r['native_ok_returns']:7d} {r['stock_fallbacks']:5d} {r['deopt_exits']:5d} "
                f"{r['cpython_ns']:10.1f} {r['v16_ns']:10.1f} {r['speedup']:7.3f}"
            )
    print(
        f"\nOVERALL: geomean={report['overall_geomean_speedup']:.3f}x "
        f"{coverage(report, report['total_cases'])} "
        f"elapsed={report['elapsed_s']:.2f}s"
    )
    if report.get("worst_5_slowdowns"):
        print("\n=== Worst-5 Tail Slowdowns ===")
        for item in report["worst_5_slowdowns"]:
            print(
                f"  {item['speedup']:6.3f}x {item['id']} "
                f"(cpy={item['cpython_ns']:.1f}ns v16={item['v16_ns']:.1f}ns) | {item['repro']}"
            )
    if report.get("top_5_missed_stock_time"):
        print("\n=== Top-5 Missed Stock-Time Black Holes ===")
        for item in report["top_5_missed_stock_time"]:
            blk = ",".join(item["blockers"][:5]) if item["blockers"] else "-"
            print(
                f"  {item['cpython_ns']:9.1f}ns {item['id']} "
                f"({item['native_target_count']}/{item['target_count']}) [{blk}] | {item['repro']}"
            )
    if report.get("blocker_clusters"):
        print("\n=== Shared Bytecode Blocker Clusters ===")
        for cl in report["blocker_clusters"]:
            print(
                f"  {cl['blocker']:20s} cases={cl['case_count']:2d} "
                f"stock_ns={cl['total_cpython_ns']:10.1f}"
            )


def _is_exact_int(val: object) -> bool:
    return type(val) is int


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def check_ratchet(
    report: dict[str, Any],
    ratchet: dict[str, Any],
    *,
    mode_override: str | None = None,
) -> tuple[list[str], list[str], str]:
    """Check leaderboard report against ratchet thresholds; returns (failures, warnings, mode)."""
    configured_mode = ratchet.get("ratchet_mode", "strict")
    phase = str(ratchet.get("phase", "")).strip()
    mode = mode_override or configured_mode
    failures: list[str] = []
    warnings: list[str] = []
    if mode not in ("strict", "refactor"):
        failures.append(f"ratchet: invalid ratchet_mode {mode!r} (expected 'strict' or 'refactor')")
        return failures, warnings, mode
    if configured_mode == "refactor" and not phase:
        failures.append("ratchet: ratchet_mode='refactor' requires a non-empty 'phase' note")

    # Archived v1 reports called aggregate participation 'native_count'. Never
    # silently substitute the stricter v2 statistic when the gate field is absent.
    if report.get("schema") == "v16.honest_leaderboard.v1":
        metric = "native_count"
    elif report.get("schema") == REPORT_SCHEMA:
        metric = PARTICIPATION_METRIC
    else:
        failures.append(f"ratchet: unsupported leaderboard schema {report.get('schema')!r}")
        return failures, warnings, mode

    def check_participation(label: str, summary: dict[str, Any], minimum: object) -> None:
        if not _is_exact_int(minimum) or minimum < 0:
            failures.append(f"ratchet[{label}]: invalid min_native_count {minimum!r}")
            return
        if metric not in summary:
            failures.append(f"ratchet[{label}]: missing participation metric {metric!r}")
            return
        observed = summary[metric]
        if not _is_exact_int(observed) or observed < 0:
            failures.append(f"ratchet[{label}]: invalid participation metric {metric}={observed!r}")
        elif observed < minimum:
            failures.append(
                f"ratchet[{label}]: {metric} {observed} < min_native_count {minimum}"
            )

    def check_speedup(label: str, observed: object, minimum: object) -> None:
        if not _is_finite_num(minimum) or minimum < 0:
            failures.append(f"ratchet[{label}]: invalid min_geomean_speedup {minimum!r}")
            return
        if not _is_finite_num(observed) or observed <= 0:
            failures.append(f"ratchet[{label}]: invalid geomean_speedup {observed!r}")
            return
        if observed < minimum:
            delta = observed - minimum
            msg = (
                f"ratchet[{label}]: geomean_speedup {observed:.4f}x "
                f"< min_geomean_speedup {minimum:.4f}x (delta={delta:+.4f}x)"
            )
            if mode == "refactor":
                warnings.append(f"[REFACTOR-WARN phase={phase or 'override'}] {msg}")
            else:
                failures.append(msg)

    by_tier = {t["tier"]: t for t in report["tiers"]}
    for tier_name, spec in ratchet.get("tiers", {}).items():
        if tier_name not in by_tier:
            failures.append(f"ratchet[{tier_name}]: tier missing from leaderboard report")
            continue
        actual = by_tier[tier_name]
        check_participation(tier_name, actual, spec.get("min_native_count"))
        check_speedup(tier_name, actual.get("geomean_speedup"), spec.get("min_geomean_speedup"))

    overall = ratchet.get("overall", {})
    if overall:
        check_participation("overall", report, overall.get("min_native_count"))
        check_speedup("overall", report.get("overall_geomean_speedup"), overall.get("min_geomean_speedup"))

    # Hard tail-risk floor applies in BOTH strict and refactor modes so regressions
    # cannot hide behind geomean or refactor warnings.
    if "min_tail_speedup" in ratchet:
        tail_min = ratchet["min_tail_speedup"]
        if not _is_finite_num(tail_min) or tail_min <= 0:
            failures.append(f"ratchet[tail]: invalid min_tail_speedup {tail_min!r}")
        else:
            # Prefer full tiers[*].results so invalid rows ranked outside worst_5 cannot hide,
            # and reject partially missing tier results rather than checking only the surviving tier.
            tiers = list(report.get("tiers") or ())
            has_any_results = any(t.get("results") is not None for t in tiers)
            case_rows: list[dict[str, Any]] = []
            incomplete_tier = False
            if has_any_results:
                for t in tiers:
                    t_results = t.get("results")
                    if t_results is None:
                        if t.get("cases") != 0:
                            incomplete_tier = True
                        continue
                    if not isinstance(t_results, (list, tuple)):
                        incomplete_tier = True
                        continue
                    if "cases" in t and (not _is_exact_int(t["cases"]) or t["cases"] != len(t_results)):
                        incomplete_tier = True
                        continue
                    case_rows.extend(t_results)
                if "total_cases" in report and (
                    not _is_exact_int(report["total_cases"]) or report["total_cases"] != len(case_rows)
                ):
                    incomplete_tier = True
            if incomplete_tier:
                failures.append("ratchet[tail]: incomplete tier results data")
            else:
                if not case_rows:
                    case_rows = list(report.get("worst_5_slowdowns") or ())
                if not case_rows:
                    failures.append("ratchet[tail]: missing case-level speedup data")
                else:
                    bad_row = next(
                        (r for r in case_rows if not _is_finite_num(r.get("speedup")) or r["speedup"] <= 0),
                        None,
                    )
                    if bad_row is not None:
                        failures.append(
                            f"ratchet[tail]: invalid case speedup {bad_row.get('id')!r}={bad_row.get('speedup')!r}"
                        )
                    else:
                        worst = min(case_rows, key=lambda r: (r["speedup"], str(r.get("id", ""))))
                        if worst["speedup"] < tail_min:
                            failures.append(
                                f"ratchet[tail]: worst case {worst['id']} speedup {worst['speedup']:.4f}x "
                                f"< min_tail_speedup {tail_min:.4f}x"
                            )
    return failures, warnings, mode


def main() -> int:
    parser = argparse.ArgumentParser(description="Honest 3-tier V16 vs CPython speedup leaderboard")
    parser.add_argument("--quick", action="store_true", help="Fast mode (<10s)")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--case", dest="case_id", help="Measure a single py315 serial PR case ID")
    parser.add_argument(
        "--check-ratchet",
        nargs="?",
        const="bench/ratchet.json",
        type=Path,
        help="Check legacy aggregate participation and speedup (default: bench/ratchet.json)",
    )
    parser.add_argument(
        "--ratchet-mode",
        choices=("strict", "refactor"),
        help="Override ratchet_mode from ratchet JSON ('strict' or 'refactor')",
    )
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.case_id is not None and args.check_ratchet is not None:
        parser.error("--case cannot be combined with --check-ratchet")
    report = run_leaderboard(
        quick=args.quick, seed=args.seed, repeats=args.repeats, case_id=args.case_id
    )
    failures: list[str] = []
    warnings: list[str] = []
    if args.check_ratchet is not None:
        ratchet = json.loads(args.check_ratchet.read_text(encoding="utf-8"))
        failures, warnings, mode = check_ratchet(report, ratchet, mode_override=args.ratchet_mode)
        report["ratchet"] = {
            "path": str(args.check_ratchet),
            "mode": mode,
            "min_native_count_metric": PARTICIPATION_METRIC,
            "phase": ratchet.get("phase", ""),
            "ok": not failures,
            "warnings": warnings,
            "failures": failures,
        }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report)
        for warn in warnings:
            print(warn, file=sys.stderr)
        for fail in failures:
            print(f"ERROR: {fail}", file=sys.stderr)
        if args.check_ratchet is not None:
            print(
                f"RATCHET ({report['ratchet']['mode']}, legacy participation + speedup): "
                f"{'PASS' if not failures else 'FAIL'} "
                f"(warnings={len(warnings)}, failures={len(failures)})"
            )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
