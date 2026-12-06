# SPDX-License-Identifier: MIT
"""Local-only Tier-3 Real-World MIDI Ecosystem Benchmark (`pretty_midi` + `mido` vs `symusic`).

Strictly local-only: NEVER run in CI/CD and requires zero third-party wheels in the core repo
environment. Compares Stock CPython 3.15 vs V16 Native JIT (and `symusic` C++ if installed)
on real-world MIDI load + `.write()` roundtrips and dumps `v16.debug.top_bailouts()` to expose
third-party bailouts (e.g., `mido.BaseMessage.__setattr__`, NumPy boundaries).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import io
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

import v16
import v16.debug


def _try_import(mod_name: str) -> Any | None:
    try:
        return importlib.import_module(mod_name)
    except ImportError:
        return None


def _default_midi_dir() -> Path | None:
    """Discover sibling `symusic/tests/testcases` relative to this script (zero hardcoded host paths)."""
    resolved = Path(__file__).resolve()
    candidates: list[Path] = []
    if len(resolved.parents) > 3:
        candidates.append(resolved.parents[3] / "symusic" / "tests" / "testcases")
    if len(resolved.parents) > 4:
        candidates.append(resolved.parents[4] / "symusic" / "tests" / "testcases")
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _discover_midi_files(midi_dir: Path | None, explicit: list[str] | None) -> list[Path]:
    """Locate explicit `--files`, or `Maestro_6.mid`, `Aicha.mid`, or fallback `*.mid`/`*.midi`."""
    if explicit:
        found: list[Path] = []
        for item in explicit:
            p = Path(item)
            if p.is_file():
                found.append(p.resolve())
                continue
            if midi_dir is not None and midi_dir.is_dir():
                matches = [
                    m
                    for m in sorted(midi_dir.rglob(item))
                    if m.is_file() and "MIDIs_corrupted" not in m.parts
                ]
                if matches:
                    found.append(matches[0])
        return found

    if midi_dir is None or not midi_dir.is_dir():
        return []

    preferred_names = ("Maestro_6.mid", "Aicha.mid")
    selected: list[Path] = []
    for name in preferred_names:
        matches = [
            m
            for m in sorted(midi_dir.rglob(name))
            if m.is_file() and "MIDIs_corrupted" not in m.parts
        ]
        if matches:
            selected.append(matches[0])
    if selected:
        return selected

    fallback = [
        m
        for m in sorted(midi_dir.rglob("*"))
        if m.is_file()
        and m.suffix.lower() in (".mid", ".midi")
        and m.name.lower() != "empty.mid"
        and "MIDIs_corrupted" not in m.parts
        and m.stat().st_size > 128
    ]
    fallback.sort(key=lambda p: (-p.stat().st_size, p.name))
    return fallback[:4]


def _run_pretty_midi_roundtrip(pretty_midi_mod: Any, midi_path: Path) -> tuple[float, float, str, int]:
    t0 = time.perf_counter_ns()
    pm = pretty_midi_mod.PrettyMIDI(str(midi_path))
    t1 = time.perf_counter_ns()
    buf = io.BytesIO()
    pm.write(buf)
    t2 = time.perf_counter_ns()
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return ((t1 - t0) / 1e6, (t2 - t1) / 1e6, digest, len(raw))


def _run_mido_roundtrip(mido_mod: Any, midi_path: Path) -> tuple[float, float, str, int]:
    t0 = time.perf_counter_ns()
    mf = mido_mod.MidiFile(str(midi_path))
    t1 = time.perf_counter_ns()
    buf = io.BytesIO()
    mf.save(file=buf)
    t2 = time.perf_counter_ns()
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return ((t1 - t0) / 1e6, (t2 - t1) / 1e6, digest, len(raw))


def _run_symusic_roundtrip(symusic_mod: Any, midi_path: Path) -> tuple[float, float, str, int]:
    t0 = time.perf_counter_ns()
    score = symusic_mod.Score(str(midi_path))
    t1 = time.perf_counter_ns()
    if hasattr(score, "dumps_midi"):
        raw = bytes(score.dumps_midi())
    else:
        with tempfile.NamedTemporaryFile(suffix=".mid") as tmp:
            score.dump_midi(tmp.name)
            raw = Path(tmp.name).read_bytes()
    t2 = time.perf_counter_ns()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return ((t1 - t0) / 1e6, (t2 - t1) / 1e6, digest, len(raw))


def _measure(fn: Any, warmup: int, iters: int) -> tuple[float, float, float, str, int]:
    for _ in range(warmup):
        fn()
    loads: list[float] = []
    writes: list[float] = []
    totals: list[float] = []
    last_digest = ""
    last_nbytes = 0
    for _ in range(iters):
        lm, wm, dig, nb = fn()
        loads.append(lm)
        writes.append(wm)
        totals.append(lm + wm)
        last_digest = dig
        last_nbytes = nb
    return (
        statistics.median(loads),
        statistics.median(writes),
        statistics.median(totals),
        last_digest,
        last_nbytes,
    )


def _print_top_bailouts(limit: int) -> None:
    bailouts = v16.debug.top_bailouts()
    print(f"\nTop V16 bailouts (showing up to {limit} of {len(bailouts)} recorded):")
    if not bailouts:
        print("  (none recorded)")
        return
    print(f"  {'Count':>8}  {'Reason':<26}  {'Observed Type':<22}  {'Function (Line)'}")
    print(f"  {'-' * 8}  {'-' * 26}  {'-' * 22}  {'-' * 36}")
    for row in bailouts[:limit]:
        cnt = int(row.get("count", 0))
        reason = str(row.get("reason", ""))
        obs = str(row.get("observed_type", ""))
        qn = str(row.get("qualname", "<unknown>"))
        ln = int(row.get("py_line", 0))
        print(f"  {cnt:8d}  {reason:<26}  {obs:<22}  {qn}:{ln}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="bench_pretty_midi_vs_symusic.py",
        description=(
            "Local-only Tier-3 MIDI ecosystem benchmark: Stock CPython vs V16 "
            "(pretty_midi + mido) vs symusic C++."
        ),
    )
    ap.add_argument(
        "--midi-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing .mid/.midi test files "
            "(default: sibling symusic/tests/testcases relative to this script)."
        ),
    )
    ap.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="Optional explicit MIDI file paths or filenames to search inside --midi-dir.",
    )
    ap.add_argument("--warmup", type=int, default=1, help="Warmup iterations per runner (default: 1).")
    ap.add_argument("--iters", type=int, default=3, help="Timed iterations per runner (default: 3).")
    ap.add_argument(
        "--v16-warmup",
        type=int,
        default=2,
        help="V16 JIT warmup threshold passed to v16.enable() (default: 2).",
    )
    ap.add_argument(
        "--top-bailouts",
        type=int,
        default=15,
        help="Maximum rows printed from v16.debug.top_bailouts() (default: 15).",
    )
    args = ap.parse_args(argv)

    pretty_midi_mod = _try_import("pretty_midi")
    mido_mod = _try_import("mido")
    symusic_mod = _try_import("symusic")

    missing = [
        pkg
        for pkg, mod in (
            ("pretty_midi", pretty_midi_mod),
            ("mido", mido_mod),
            ("symusic", symusic_mod),
        )
        if mod is None
    ]
    if missing:
        print(f"[info] Optional local wheels not installed: {', '.join(missing)}")
        print(f"       Install locally (never commit to uv.lock): uv pip install {' '.join(missing)}")

    if pretty_midi_mod is None and mido_mod is None and symusic_mod is None:
        print("[skip] None of pretty_midi, mido, or symusic are installed in this environment.")
        return 0

    midi_dir = args.midi_dir if args.midi_dir is not None else _default_midi_dir()
    midi_files = _discover_midi_files(midi_dir, args.files)
    if not midi_files:
        if args.files:
            print(f"[skip] Could not locate requested MIDI file(s): {', '.join(args.files)}")
        elif midi_dir is None or not midi_dir.is_dir():
            print("[skip] Could not locate MIDI testcase directory.")
            print("       Pass --midi-dir <path-to-midi-folder>, --files <file.mid>, or clone sibling symusic repo.")
        else:
            print(f"[skip] No .mid/.midi files found under {midi_dir}")
        return 0

    root_label = str(midi_dir) if (midi_dir is not None and midi_dir.is_dir()) else "(explicit --files)"
    print(f"MIDI testcase root: {root_label}")
    print(
        f"Targets: {', '.join(p.name for p in midi_files)} "
        f"(warmup={args.warmup}, iters={args.iters}, v16_warmup={args.v16_warmup})\n"
    )

    py_engine_name = "pretty_midi+mido" if pretty_midi_mod is not None else ("mido" if mido_mod is not None else "")
    v16_ran = False

    for midi_path in midi_files:
        fsize_kb = midi_path.stat().st_size / 1024.0
        print(f"=== {midi_path.name} ({fsize_kb:.1f} KiB) ===")
        print(f"  {'Runner':<28} {'Load (ms)':>10} {'Write (ms)':>11} {'Total (ms)':>11} {'vs CPython':>11}  {'Digest'}")
        print(f"  {'-' * 28} {'-' * 10} {'-' * 11} {'-' * 11} {'-' * 11}  {'-' * 16}")

        cp_total = 0.0
        cp_digest = ""

        if py_engine_name:
            runner_fn = (
                (lambda p=midi_path: _run_pretty_midi_roundtrip(pretty_midi_mod, p))
                if pretty_midi_mod is not None
                else (lambda p=midi_path: _run_mido_roundtrip(mido_mod, p))
            )

            v16.disable()
            cp_l, cp_w, cp_total, cp_digest, cp_nb = _measure(runner_fn, args.warmup, args.iters)
            print(
                f"  {f'CPython ({py_engine_name})':<28} "
                f"{cp_l:10.3f} {cp_w:11.3f} {cp_total:11.3f} {'1.00x':>11}  {cp_digest} ({cp_nb}B)"
            )

            v16.stats(reset=True)
            v16.enable(warmup=args.v16_warmup)
            v16_ran = True
            v_l, v_w, v_total, v_digest, v_nb = _measure(runner_fn, args.warmup, args.iters)
            v16.disable()
            speedup = cp_total / v_total if v_total > 0 else 0.0
            status = "" if v_digest == cp_digest else " [MISMATCH!]"
            print(
                f"  {f'V16 JIT ({py_engine_name})':<28} "
                f"{v_l:10.3f} {v_w:11.3f} {v_total:11.3f} {speedup:10.2f}x  {v_digest} ({v_nb}B){status}"
            )
            if v_digest != cp_digest:
                sys.stderr.write(
                    f"[FAIL] Output digest mismatch on {midi_path.name}: V16={v_digest} != CPython={cp_digest}\n"
                )
                return 1

        if symusic_mod is not None:
            s_l, s_w, s_total, s_digest, s_nb = _measure(
                lambda p=midi_path: _run_symusic_roundtrip(symusic_mod, p),
                args.warmup,
                args.iters,
            )
            ratio = f"{(cp_total / s_total):10.2f}x" if cp_total > 0 and s_total > 0 else f"{'n/a':>11}"
            print(
                f"  {'symusic (C++20 -O3)':<28} "
                f"{s_l:10.3f} {s_w:11.3f} {s_total:11.3f} {ratio}  {s_digest} ({s_nb}B)"
            )
        print()

    if v16_ran:
        st = v16.stats()
        print(
            "V16 runtime stats: "
            f"compiled_functions={st.get('compiled_functions', 0)}, "
            f"native_calls={st.get('native_calls', 0)}, "
            f"bailouts={st.get('bailouts', 0)}"
        )
        _print_top_bailouts(args.top_bailouts)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
