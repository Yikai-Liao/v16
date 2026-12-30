# SPDX-License-Identifier: MIT
"""Gate 5: Honest 3-tier speedup leaderboard vs stock CPython (never drops uncompiled cases).

Interface contract:
  - Compares `v16.disabled()` (stock CPython) vs `v16.enable(warmup=2)` across:
      * Tier 1: Scalar/Math (`scalar_algebra`)
      * Tier 2: Core Python (`callable_dispatch`, `object_layout_sroa`, `container_bytes_str`,
        `strip_simd`, `deopt_exceptions`)
      * Tier 3: Real-World Composites (`canonical_suites`, `realworld_composites`)
  - Attributes native execution strictly via per-target `inspect(fn)["native_ok_returns"]`,
    `stock_fallbacks`, and `deopt_exits` (partial fallbacks never count as `truly_native`).
  - Computes every tier's geometric mean speedup across ALL cases in the tier, including
    uncompiled and fallback cases at their real measured ~1.0x (or slower) wall-clock ratio.
  - Supports `--check-ratchet [bench/ratchet.json]` and `--ratchet-mode {strict,refactor}`:
      * `strict` fails on any `native_count` or `geomean_speedup` regression.
      * `refactor` prints loud `[REFACTOR-WARN]` deltas for temporary speedup dips while
        still enforcing correctness and `native_count >= min_native_count`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from suites._registry import (
    CASES,
    REQUIRED_INSPECT_COUNTER_KEYS,
    canonical,
    extract_target_functions,
)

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

    compiled = any(s["compiled"] for s in after)
    native_ok_returns = sum(max(0, a["native_ok_returns"] - b["native_ok_returns"]) for b, a in zip(before, after))
    stock_fallbacks = sum(max(0, a["stock_fallbacks"] - b["stock_fallbacks"]) for b, a in zip(before, after))
    deopt_exits = sum(max(0, a["deopt_exits"] - b["deopt_exits"]) for b, a in zip(before, after))
    truly_native = is_truly_native(
        compiled=compiled,
        native_ok_returns=native_ok_returns,
        stock_fallbacks=stock_fallbacks,
        deopt_exits=deopt_exits,
    )
    partial_native = compiled and native_ok_returns > 0 and not truly_native
    speedup = cpython_ns / v16_ns
    return {
        "id": case.id,
        "operation": case.operation,
        "repeats": n_rep,
        "compiled": compiled,
        "truly_native": truly_native,
        "partial_native": partial_native,
        "native_ok_returns": native_ok_returns,
        "stock_fallbacks": stock_fallbacks,
        "deopt_exits": deopt_exits,
        "cpython_ns": round(cpython_ns, 2),
        "v16_ns": round(v16_ns, 2),
        "speedup": round(speedup, 4),
    }


def _geomean(values: list[float]) -> float:
    return math.exp(statistics.mean(math.log(max(1e-9, v)) for v in values))


def run_leaderboard(*, quick: bool = False, seed: int = 42, repeats: int | None = None) -> dict[str, Any]:
    """Run honest 3-tier benchmark comparison and return structured report."""
    import v16

    started = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    tier_summaries: list[dict[str, Any]] = []
    pr_serial = [c for c in CASES if c.lane == "py315" and c.pr and c.execution == "serial"]
    try:
        for tier_name, ops in TIERS:
            tier_cases = [c for c in pr_serial if c.operation in ops]
            rows = [_measure_case(v16, case, seed, repeats, quick) for case in tier_cases]
            all_rows.extend(rows)
            native_count = sum(1 for r in rows if r["truly_native"])
            tier_summaries.append({
                "tier": tier_name,
                "cases": len(rows),
                "compiled_count": sum(1 for r in rows if r["compiled"]),
                "native_count": native_count,
                "native_pct": round(100.0 * native_count / len(rows), 2) if rows else 0.0,
                "geomean_speedup": round(_geomean([r["speedup"] for r in rows]), 4) if rows else 1.0,
                "results": rows,
            })
    finally:
        v16.disable()
    total_native = sum(1 for r in all_rows if r["truly_native"])
    return {
        "schema": "v16.honest_leaderboard.v1",
        "quick": quick,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "total_cases": len(all_rows),
        "native_count": total_native,
        "native_pct": round(100.0 * total_native / len(all_rows), 2) if all_rows else 0.0,
        "overall_geomean_speedup": round(_geomean([r["speedup"] for r in all_rows]), 4) if all_rows else 1.0,
        "tiers": tier_summaries,
    }


def _print_table(report: dict[str, Any]) -> None:
    for tier in report["tiers"]:
        print(
            f"\n=== {tier['tier']} "
            f"(geomean={tier['geomean_speedup']:.3f}x, native={tier['native_count']}/{tier['cases']} "
            f"= {tier['native_pct']:.1f}%) ==="
        )
        print(f"{'case':58s} {'nat':3s} {'nat_ok':>7s} {'fb':>5s} {'deopt':>5s} {'cpy_ns':>10s} {'v16_ns':>10s} {'x':>7s}")
        for r in tier["results"]:
            flag = "Y" if r["truly_native"] else ("P" if r.get("partial_native") else "N")
            print(
                f"{r['id']:58s} {flag:3s} "
                f"{r['native_ok_returns']:7d} {r['stock_fallbacks']:5d} {r['deopt_exits']:5d} "
                f"{r['cpython_ns']:10.1f} {r['v16_ns']:10.1f} {r['speedup']:7.3f}"
            )
    print(
        f"\nOVERALL: geomean={report['overall_geomean_speedup']:.3f}x "
        f"native={report['native_count']}/{report['total_cases']} ({report['native_pct']:.1f}%) "
        f"elapsed={report['elapsed_s']:.2f}s"
    )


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

    by_tier = {t["tier"]: t for t in report["tiers"]}
    for tier_name, spec in ratchet.get("tiers", {}).items():
        if tier_name not in by_tier:
            failures.append(f"ratchet[{tier_name}]: tier missing from leaderboard report")
            continue
        actual = by_tier[tier_name]
        min_nat = int(spec["min_native_count"])
        min_geo = float(spec["min_geomean_speedup"])
        if actual["native_count"] < min_nat:
            failures.append(
                f"ratchet[{tier_name}]: native_count {actual['native_count']} < min_native_count {min_nat}"
            )
        if actual["geomean_speedup"] < min_geo:
            delta = actual["geomean_speedup"] - min_geo
            msg = (
                f"ratchet[{tier_name}]: geomean_speedup {actual['geomean_speedup']:.4f}x "
                f"< min_geomean_speedup {min_geo:.4f}x (delta={delta:+.4f}x)"
            )
            if mode == "refactor":
                warnings.append(f"[REFACTOR-WARN phase={phase or 'override'}] {msg}")
            else:
                failures.append(msg)

    overall = ratchet.get("overall", {})
    if overall:
        min_nat = int(overall["min_native_count"])
        min_geo = float(overall["min_geomean_speedup"])
        if report["native_count"] < min_nat:
            failures.append(
                f"ratchet[overall]: native_count {report['native_count']} < min_native_count {min_nat}"
            )
        if report["overall_geomean_speedup"] < min_geo:
            delta = report["overall_geomean_speedup"] - min_geo
            msg = (
                f"ratchet[overall]: geomean_speedup {report['overall_geomean_speedup']:.4f}x "
                f"< min_geomean_speedup {min_geo:.4f}x (delta={delta:+.4f}x)"
            )
            if mode == "refactor":
                warnings.append(f"[REFACTOR-WARN phase={phase or 'override'}] {msg}")
            else:
                failures.append(msg)
    return failures, warnings, mode


def main() -> int:
    parser = argparse.ArgumentParser(description="Honest 3-tier V16 vs CPython speedup leaderboard")
    parser.add_argument("--quick", action="store_true", help="Fast mode (<10s)")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int)
    parser.add_argument(
        "--check-ratchet",
        nargs="?",
        const="bench/ratchet.json",
        type=Path,
        help="Validate tiers and overall metrics against ratchet JSON (default: bench/ratchet.json)",
    )
    parser.add_argument(
        "--ratchet-mode",
        choices=("strict", "refactor"),
        help="Override ratchet_mode from ratchet JSON ('strict' or 'refactor')",
    )
    args = parser.parse_args()
    report = run_leaderboard(quick=args.quick, seed=args.seed, repeats=args.repeats)
    failures: list[str] = []
    warnings: list[str] = []
    if args.check_ratchet is not None:
        ratchet = json.loads(args.check_ratchet.read_text(encoding="utf-8"))
        failures, warnings, mode = check_ratchet(report, ratchet, mode_override=args.ratchet_mode)
        report["ratchet"] = {
            "path": str(args.check_ratchet),
            "mode": mode,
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
                f"RATCHET ({report['ratchet']['mode']}): "
                f"{'PASS' if not failures else 'FAIL'} "
                f"(warnings={len(warnings)}, failures={len(failures)})"
            )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
