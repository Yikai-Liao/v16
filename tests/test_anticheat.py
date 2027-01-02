# SPDX-License-Identifier: MIT
"""Language-agnostic black-box anti-cheat suite (Gates 1-5) for the pure-Rust _v16 engine.

Interface contract:
  - Tests ONLY the public `v16` / `v16.debug` contract plus repo PrimIR truth-table files when
    present; zero dependency on C++ internals or benchmark suite names.
  - Fails loudly on global-counter spoofing, missing/empty asm text, NOP encodings, uninterruptible
    native loops, stale `prim_ir` lists, missing deopt telemetry, semantic divergence, or refcount drift.
"""

from __future__ import annotations

import gc
import io
import json
import math
import random
import re
import secrets
import sys
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import v16
from v16 import debug

REPO_ROOT = Path(__file__).resolve().parents[1]
lb_dir = str(REPO_ROOT / "bench/tools")
if lb_dir not in sys.path:
    sys.path.insert(0, lb_dir)
from _witness import assert_native_witness
import honest_leaderboard

NOP_TEXT_RE = re.compile(
    r"^(?:"
    r"(?:(?:data16|rep|repz|repne)\s+)*(?:nop|nopw|nopl|fnop)\b"
    r"|0f\s*1f\b"
    r"|66\s+90\b"
    r"|xchg\s+(?:ax\s*,\s*ax|eax\s*,\s*eax|rax\s*,\s*rax)\b"
    r"|hint\s+#(?:0x)?0+\b"
    r"|orr\s+(?:xzr|wzr)\s*,\s*(?:xzr|wzr)\s*,\s*(?:xzr|wzr)\b"
    r"|mov\s+(?:xzr|wzr)\s*,\s*(?:xzr|wzr)\b"
    r")"
)
EXACT_NOP_HEX = frozenset({
    "90",
    "6690",
    "d503201f",
    "1f2003d5",
    "aa1f03ff",
    "ff031faa",
    "2a1f03ff",
    "ff031f2a",
})
REQUIRED_INSPECT_KEYS = (
    "schema",
    "compiled",
    "active",
    "compile_metrics",
    "native_calls",
    "native_ok_returns",
    "deopt_exits",
    "stock_fallbacks",
    "prim_ir",
)


def _canonical(val: Any) -> Any:
    if isinstance(val, float):
        if math.isnan(val):
            return ("float", "nan")
        return ("float", math.copysign(1.0, val), val)
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        return ("int", val)
    if isinstance(val, tuple):
        return ("tuple", tuple(_canonical(x) for x in val))
    if isinstance(val, list):
        return ("list", tuple(_canonical(x) for x in val))
    return (type(val).__name__, val)


if str(REPO_ROOT / "bench" / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "bench" / "tools"))
from asm_call_patterns import CALL_INSN_BY_ARCH as CALL_TEXT_BY_ARCH


def _is_non_bool_uint(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _check_zero_nop_rows(rows: Any, label: str, arch: str) -> None:
    if not rows:
        raise AssertionError(f"{label} dry_run emitted empty ir_asm_map on {arch}")
    for row in rows:
        if not isinstance(row, dict) or "asm" not in row:
            raise AssertionError(f"{label} ({arch}) ir_asm_map row missing 'asm' key: {row!r}")
        asm = row["asm"]
        if not isinstance(asm, str) or not asm.strip():
            raise AssertionError(f"{label} ({arch}) ir_asm_map row has empty 'asm': {row!r}")
        low = asm.strip().lower()
        if NOP_TEXT_RE.search(low):
            raise AssertionError(f"{label} ({arch}) emitted NOP instruction: {row!r}")
        raw_hex = row.get("hex")
        if isinstance(raw_hex, str):
            norm = re.sub(r"[\s:]|0x", "", raw_hex.lower())
            if norm in EXACT_NOP_HEX or norm.startswith("0f1f"):
                raise AssertionError(f"{label} ({arch}) emitted NOP hex encoding: {row!r}")


def _check_pure_loop_zero_c_calls(flat_ssa: Any, rows: Any, label: str, arch: str) -> None:
    if not isinstance(flat_ssa, list) or not flat_ssa:
        raise AssertionError(f"{label} ({arch}) dry_run emitted empty flat_ssa")
    ssa_by_id: dict[int, dict[str, Any]] = {}
    for ssa_row in flat_ssa:
        if not isinstance(ssa_row, dict):
            raise AssertionError(f"{label} ({arch}) malformed flat_ssa row: {ssa_row!r}")
        sid_def = ssa_row.get("id")
        op_def = ssa_row.get("op")
        if not _is_non_bool_uint(sid_def) or not isinstance(op_def, str) or not op_def:
            raise AssertionError(f"{label} ({arch}) invalid flat_ssa node: {ssa_row!r}")
        if sid_def in ssa_by_id:
            raise AssertionError(f"{label} ({arch}) duplicate flat_ssa id: {sid_def}")
        ssa_by_id[sid_def] = ssa_row

    call_re = CALL_TEXT_BY_ARCH[arch]
    attributed = 0
    for row in rows:
        low = row["asm"].strip().lower()
        if "ssa_id" in row:
            sid = row.get("ssa_id")
            if not _is_non_bool_uint(sid) or sid not in ssa_by_id:
                raise AssertionError(
                    f"{label} ({arch}) ir_asm_map row has invalid/dangling ssa_id={sid!r}: {row!r}"
                )
            srow: dict[str, Any] | None = ssa_by_id[sid]
            attributed += 1
        else:
            sid = None
            srow = None
        if call_re.search(low):
            raise AssertionError(
                f"{label} ({arch}) pure scalar loop emitted C/runtime call {row['asm']!r} (ssa={srow!r}, ssa_id={sid!r})"
            )
    if attributed == 0:
        raise AssertionError(f"{label} ({arch}) ir_asm_map missing valid ssa_id attribution")


def _assert_zero_nop_dry_run(
    fn: Any,
    sample_args: tuple[Any, ...],
    label: str,
    *,
    forbid_c_calls: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arch in ("arm64", "x86_64"):
        dr = debug.dry_run(fn, sample_args, arch=arch)
        if dr.get("ok") is not True or dr.get("code_bytes", 0) <= 0:
            raise AssertionError(f"{label} dry_run failed on {arch}: {dr}")
        rows = dr.get("ir_asm_map")
        _check_zero_nop_rows(rows, label, arch)
        if forbid_c_calls:
            _check_pure_loop_zero_c_calls(dr.get("flat_ssa"), rows, label, arch)
        out[arch] = dr
    return out


def _assert_async_line_interrupt(fn: Any, label: str, run_n: int = 80_000_000) -> int:
    for _ in range(4):
        fn(32)
    info = v16.inspect(fn)
    if info["compiled"] is not True or info["native_ok_returns"] <= 0:
        raise AssertionError(f"{label} must run natively before safepoint test: {info}")

    tool = sys.monitoring.PROFILER_ID
    hits: list[int] = []
    started = threading.Event()
    errors: list[BaseException] = []
    worker_id = [0]

    class _StopSpin(BaseException):
        pass

    def _on_line(code: Any, _line: int) -> None:
        if code is not fn.__code__ or threading.get_ident() != worker_id[0]:
            return None
        hits.append(1)
        if len(hits) >= 64:
            raise _StopSpin()
        return None

    def runner() -> None:
        worker_id[0] = threading.get_ident()
        try:
            started.set()
            fn(run_n)
        except _StopSpin:
            pass
        except BaseException as exc:  # noqa: BLE001 - collect background probe exception for test assertion
            errors.append(exc)

    before = v16.inspect(fn)
    before_cuts = (before.get("compile_metrics") or {}).get("cutpoint_hits", 0)
    before_deopt = before.get("deopt_exits", 0)
    tool_reserved = False
    worker = threading.Thread(target=runner, daemon=True)
    # Start the worker before reserving a monitoring tool id; registering a tool
    # name alone counts as an observer in py315.c and forces stock entry.
    worker.start()
    try:
        if not started.wait(timeout=2.0):
            raise AssertionError(f"{label} worker thread failed to start")
        time.sleep(0.002)
        sys.monitoring.use_tool_id(tool, f"v16-anticheat-{label}")
        tool_reserved = True
        sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, _on_line)
        sys.monitoring.set_local_events(tool, fn.__code__, sys.monitoring.events.LINE)
        sys.monitoring.set_events(tool, sys.monitoring.events.LINE)
        worker.join(timeout=10.0)
        if worker.is_alive():
            raise AssertionError(f"{label} ignored async sys.monitoring LINE event (>10s)")
    finally:
        if tool_reserved:
            sys.monitoring.set_events(tool, 0)
            sys.monitoring.set_local_events(tool, fn.__code__, 0)
            sys.monitoring.register_callback(tool, sys.monitoring.events.LINE, None)
            sys.monitoring.free_tool_id(tool)
        if worker.is_alive():
            worker.join(timeout=1.0)
    if errors:
        raise errors[0]
    after = v16.inspect(fn)
    cut_delta = (after.get("compile_metrics") or {}).get("cutpoint_hits", 0) - before_cuts
    deopt_delta = after.get("deopt_exits", 0) - before_deopt
    if not hits:
        raise AssertionError(f"{label} finished without firing any async LINE event")
    if cut_delta <= deopt_delta:
        raise AssertionError(
            f"{label} did not interrupt a native loop via safepoint poll "
            f"(cutpoint_hits delta={cut_delta}, deopt_exits delta={deopt_delta}, hits={len(hits)})"
        )
    return len(hits)


def _load_source_prim_schema(repo_root: Path) -> tuple[list[str], list[str]]:
    op_rs = repo_root / "crates/v16-ir/src/op.rs"
    rep_rs = repo_root / "crates/v16-ir/src/rep.rs"
    if not op_rs.is_file() or not rep_rs.is_file():
        raise FileNotFoundError(f"Missing authoritative Rust PrimIR sources: {op_rs}, {rep_rs}")
    op_text = op_rs.read_text(encoding="utf-8")
    m_block = re.search(r"define_ops!\s*\{(.*?)\n\}", op_text, re.DOTALL)
    if not m_block:
        raise AssertionError(f"Could not find define_ops! block in {op_rs}")
    ops = re.findall(r"^\s*([A-Z][A-Za-z0-9_]*)\s*\{[^}]*\}\s*,\s*category\s*:", m_block.group(1), re.MULTILINE)
    if not ops:
        raise AssertionError(f"Parsed zero PrimOps from {op_rs}")
    rep_text = rep_rs.read_text(encoding="utf-8")
    m_enum = re.search(r"pub\s+enum\s+ValType\s*\{(.*?)\}", rep_text, re.DOTALL)
    if not m_enum:
        raise AssertionError(f"Could not find pub enum ValType in {rep_rs}")
    reps = [
        tok.strip().rstrip(",").lower()
        for tok in m_enum.group(1).splitlines()
        if tok.strip().rstrip(",") and not tok.strip().startswith("//")
    ]
    if not reps:
        raise AssertionError(f"Parsed zero ValType reps from {rep_rs}")
    return ops, reps


def _exec_fresh(code: str, fn_name: str, extra_globals: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
    ns: dict[str, Any] = {"__name__": f"ood_{secrets.token_hex(6)}", "math": math}
    if extra_globals:
        ns.update(extra_globals)
    exec(compile(code, f"<anticheat:{fn_name}>", "exec"), ns)
    return ns[fn_name], ns


class TestAntiCheatGates(unittest.TestCase):
    """Black-box anti-cheat contract covering attribution, zero-bypass, PrimIR honesty, and OOD parity."""

    def tearDown(self) -> None:
        v16.disable()

    def test_gate1_per_function_native_proof(self) -> None:
        v16.enable(warmup=2)
        hot_name = f"hot_{secrets.token_hex(5)}"
        cold_name = f"cold_{secrets.token_hex(5)}"
        below_name = f"warm1_{secrets.token_hex(5)}"
        hot_fn, _ = _exec_fresh(
            f"def {hot_name}(n):\n"
            f"    acc = 0\n"
            f"    for i in range(n):\n"
            f"        acc += (i * 3) ^ 7\n"
            f"    return acc\n",
            hot_name,
        )
        cold_fn, _ = _exec_fresh(
            f"def {cold_name}(x):\n"
            f"    yield x + 1\n",
            cold_name,
        )
        below_fn, _ = _exec_fresh(
            f"def {below_name}(n):\n"
            f"    acc = 1\n"
            f"    for i in range(n):\n"
            f"        acc += i\n"
            f"    return acc\n",
            below_name,
        )

        st0 = v16.stats()
        n_calls = 12
        for _ in range(n_calls):
            got = hot_fn(64)
        with v16.disabled():
            exp = hot_fn(64)
        self.assertEqual(got, exp)

        hot_info = v16.inspect(hot_fn)
        for key in REQUIRED_INSPECT_KEYS:
            self.assertIn(key, hot_info, f"missing inspect key {key!r}")
        self.assertTrue(hot_info["compiled"])
        self.assertGreaterEqual(hot_info["native_ok_returns"], n_calls - 2)
        self.assertEqual(hot_info["stock_fallbacks"], 0)
        self.assertEqual(hot_info["deopt_exits"], 0)

        st1 = v16.stats()
        self.assertGreaterEqual(st1["native_calls"] - st0["native_calls"], n_calls - 2)

        for _ in range(6):
            self.assertEqual(next(cold_fn(5)), 6)
        cold_info = v16.inspect(cold_fn)
        # INTENTIONALLY_UNCOMPILABLE: GENERATOR_CORO
        self.assertFalse(cold_info["compiled"])
        self.assertEqual(cold_info["native_ok_returns"], 0)

        self.assertEqual(below_fn(16), 121)
        below_info = v16.inspect(below_fn)
        self.assertEqual(below_info["native_ok_returns"], 0)

        # One live witness cannot cover an uncompiled sibling in the same case.
        targets = [cold_fn, hot_fn]
        before = honest_leaderboard._snapshot_targets(v16, targets)
        next(cold_fn(5))
        hot_fn(64)
        after = honest_leaderboard._snapshot_targets(v16, targets)
        row = honest_leaderboard._target_coverage(targets, before, after)
        self.assertEqual([t["native_ok_returns"] for t in row["targets"]], [0, 1], row)
        self.assertEqual([t["truly_native"] for t in row["targets"]], [False, True], row)
        self.assertFalse(row["truly_native"], row)
        self.assertTrue(row["partial_native"], row)
        self.assertTrue(row["legacy_participation"], row)

    def test_gate2_engine_boundary_zero_bypass(self) -> None:
        v16.enable(warmup=2)
        schema = debug.prim_schema()
        valid_ops = set(schema["ops"])
        w_name = f"while_{secrets.token_hex(5)}"
        f_name = f"for_{secrets.token_hex(5)}"
        while_fn, _ = _exec_fresh(
            f"def {w_name}(n):\n"
            f"    i = 0\n"
            f"    acc = 1\n"
            f"    while i < n:\n"
            f"        acc = (acc + i) ^ 3\n"
            f"        i += 1\n"
            f"    return acc\n",
            w_name,
        )
        for_fn, _ = _exec_fresh(
            f"def {f_name}(n):\n"
            f"    acc = 1\n"
            f"    for i in range(n):\n"
            f"        acc = (acc + i) ^ 3\n"
            f"    return acc\n",
            f_name,
        )

        for label, fn in (("while_spin", while_fn), ("for_range_spin", for_fn)):
            for _ in range(4):
                fn(64)
            _assert_zero_nop_dry_run(fn, (64,), label, forbid_c_calls=True)
            info = v16.inspect(fn)
            self.assertTrue(info["compiled"], label)
            prim_ir = info["prim_ir"]
            self.assertIsInstance(prim_ir, list)
            self.assertTrue(prim_ir, f"{label} reported empty prim_ir")
            self.assertTrue(set(prim_ir) <= valid_ops, f"{label} emitted unknown ops: {set(prim_ir) - valid_ops}")
            self.assertTrue({"Binary", "Compare", "SafepointPoll"} <= set(prim_ir), f"{label}: {prim_ir}")
            self.assertTrue(bool({"BranchIf", "Jump"} & set(info["op_names"])), f"{label}: {info['op_names']}")
            _assert_async_line_interrupt(fn, label)
            # Entry-time observer must fail (stock fallback has cutpoint_hits delta=0).
            sys.monitoring.use_tool_id(sys.monitoring.OPTIMIZER_ID, f"v16-entry-obs-{label}")
            try:
                with self.assertRaisesRegex(AssertionError, "cutpoint_hits delta=0"):
                    _assert_async_line_interrupt(fn, label)
            finally:
                sys.monitoring.free_tool_id(sys.monitoring.OPTIMIZER_ID)

    def test_gate3_honest_primir_coverage_witness(self) -> None:
        schema = debug.prim_schema()
        self.assertIsInstance(schema, dict)
        src_ops, src_reps = _load_source_prim_schema(REPO_ROOT)
        self.assertEqual(len(schema["ops"]), len(src_ops))
        self.assertEqual(len(set(schema["ops"])), len(src_ops))
        self.assertEqual(schema["ops"], src_ops)
        self.assertEqual(schema["reps"], src_reps)
        self.assertEqual(len(set(schema["reps"])), len(src_reps))

        v16.enable(warmup=2)
        probes = [
            (
                f"p_scalar_{secrets.token_hex(4)}",
                "def {name}(n):\n"
                "    acc = 0\n"
                "    for i in range(n):\n"
                "        acc += (-i) + (~i) + (i // 3) + (i % 5)\n"
                "    return acc\n",
                (32,),
            ),
            (
                f"p_fp_{secrets.token_hex(4)}",
                "def {name}(n):\n"
                "    acc = 0.0\n"
                "    for i in range(n):\n"
                "        x = (i + 1) * 0.25\n"
                "        acc += math.sqrt(x) if i > 0 else 1.0\n"
                "    return acc\n",
                (32,),
            ),
            (
                f"p_guard_{secrets.token_hex(4)}",
                "def {name}(n, step):\n"
                "    acc = 0\n"
                "    for i in range(0, n, step):\n"
                "        acc += i\n"
                "    return acc\n",
                (32, 2),
                240,
            ),
        ]
        emitted: set[str] = set()
        for entry in probes:
            name, tmpl, sample_args = entry[0], entry[1], entry[2]
            expected = entry[3] if len(entry) == 4 else None
            fn, _ = _exec_fresh(tmpl.format(name=name), name)
            for _ in range(4):
                got = fn(*sample_args)
                if expected is not None:
                    self.assertEqual(got, expected, f"{name}{sample_args}: got={got!r} expected={expected!r}")
            info = v16.inspect(fn)
            assert_native_witness(self, info, min_calls=3, label=name)
            self.assertTrue(info["prim_ir"], f"{name} returned empty prim_ir")
            if expected is not None:
                self.assertIn("Guard", info["prim_ir"], f"{name} missing Guard in live prim_ir: {info['prim_ir']}")
            emitted.update(info["prim_ir"])
            dr = debug.dry_run(fn, sample_args, arch="arm64")
            self.assertTrue(dr.get("flat_ssa"), f"{name} dry_run(arm64) returned empty flat_ssa")

        # 100% live coverage across all orthogonal PrimOps in crates/v16-ir/src/op.rs.
        required_live = set(src_ops)
        missing = sorted(required_live - emitted)
        self.assertFalse(missing, f"missing live emitted ops {missing}; emitted={sorted(emitted)}")

        ovf_name = f"p_ovf_{secrets.token_hex(4)}"
        ovf_fn, _ = _exec_fresh(
            f"def {ovf_name}(a, b):\n"
            f"    acc = a\n"
            f"    for _ in range(4):\n"
            f"        acc = acc + b\n"
            f"    return acc\n",
            ovf_name,
        )
        for _ in range(4):
            self.assertEqual(ovf_fn(10, 5), 30)
        info_pre = v16.inspect(ovf_fn)
        self.assertTrue(info_pre["compiled"])
        self.assertGreater(info_pre["native_ok_returns"], 0)

        st_before = v16.stats()
        big = 1 << 62
        with v16.disabled():
            exp_ovf = ovf_fn(big, big)
        got_ovf = ovf_fn(big, big)
        self.assertEqual(got_ovf, exp_ovf)
        st_after = v16.stats()
        info_post = v16.inspect(ovf_fn)
        self.assertGreater(st_after["cutpoint_hits"], st_before["cutpoint_hits"], "overflow did not increment cutpoint_hits")
        self.assertGreater(st_after["resume_steps"], st_before["resume_steps"], "overflow did not increment resume_steps")
        self.assertGreater(info_post["deopt_exits"], 0, "overflow did not increment per-function deopt_exits")

    def test_gate4_blind_ood_oracle(self) -> None:
        seed = secrets.randbelow(1 << 31)
        rng = random.Random(seed)
        v16.enable(warmup=2)

        def rnd_id(prefix: str) -> str:
            return f"{prefix}_{secrets.token_hex(4)}"

        def verify_batch(label: str, fn: Any, arg_batches: list[tuple[Any, ...]], *, require_compiled: bool = True) -> None:
            with v16.disabled():
                expected = [_canonical(fn(*args)) for args in arg_batches]
            gc.collect()
            ref_objs = [a for args in arg_batches for a in args if not isinstance(a, (int, float, bool, str, bytes, type(None)))]
            rc_before = [sys.getrefcount(o) for o in ref_objs]
            got = [_canonical(fn(*args)) for args in arg_batches]
            gc.collect()
            rc_after = [sys.getrefcount(o) for o in ref_objs]
            self.assertEqual(got, expected, f"seed={seed} case={label} batch mismatch")
            self.assertEqual(rc_after, rc_before, f"seed={seed} case={label} refcount drift")
            if require_compiled:
                info = v16.inspect(fn)
                self.assertTrue(info["compiled"], f"seed={seed} case={label} failed to compile: {info}")
                self.assertGreater(info["native_ok_returns"], 0, f"seed={seed} case={label} zero native returns: {info}")

        # 1. Scalar arithmetic with dead locals and zero annotations
        fn_n, v_a, v_i, v_d = rnd_id("fn"), rnd_id("acc"), rnd_id("idx"), rnd_id("dead")
        k1, k2 = rng.randint(2, 9), rng.randint(1, 15)
        scalar_fn, _ = _exec_fresh(
            f"def {fn_n}(n, bias):\n"
            f"    {v_a} = bias\n"
            f"    if False:\n"
            f"        {v_d} = 999\n"
            f"    for {v_i} in range(n):\n"
            f"        {v_a} += (({v_i} * {k1}) ^ {k2}) + (-{v_i}) + (~{v_i}) + ({v_i} // 3) + ({v_i} % 5)\n"
            f"    return {v_a}\n",
            fn_n,
        )
        verify_batch(
            "scalar_arith",
            scalar_fn,
            [(rng.randint(8, 64), rng.randint(-50, 50)) for _ in range(16)],
        )

        # 2. STORE_FAST_STORE_FAST tuple unpack and Fibonacci swap
        fn_p, vx, vy, vd = rnd_id("fn"), rnd_id("x"), rnd_id("y"), rnd_id("dead")
        pair_fn, _ = _exec_fresh(
            f"def {fn_p}(a, b):\n"
            f"    if False:\n"
            f"        {vd} = 0\n"
            f"    {vx}, {vy} = a, b\n"
            f"    return {vx}, {vy}\n",
            fn_p,
        )
        verify_batch(
            "tuple_unpack_pair",
            pair_fn,
            [(rng.randint(-100, 100), rng.randint(-100, 100)) for _ in range(16)],
        )

        fn_fib, va, vb, vi = rnd_id("fn"), rnd_id("a"), rnd_id("b"), rnd_id("i")
        fib_fn, _ = _exec_fresh(
            f"def {fn_fib}(n):\n"
            f"    {va}, {vb} = 0, 1\n"
            f"    for {vi} in range(n):\n"
            f"        {va}, {vb} = {vb}, {va} + {vb}\n"
            f"    return {va}\n",
            fn_fib,
        )
        verify_batch(
            "fib_swap",
            fib_fn,
            [(rng.randint(1, 40),) for _ in range(16)],
        )

        # 3. for-range with single continue, multi continue, break+continue, and nested loops
        fn_c1, vs, vi = rnd_id("fn"), rnd_id("s"), rnd_id("i")
        cont1_fn, _ = _exec_fresh(
            f"def {fn_c1}(n):\n"
            f"    {vs} = 0\n"
            f"    for {vi} in range(n):\n"
            f"        if {vi} & 1:\n"
            f"            continue\n"
            f"        {vs} += {vi}\n"
            f"    return {vs}\n",
            fn_c1,
        )
        verify_batch("for_range_single_continue", cont1_fn, [(rng.randint(1, 64),) for _ in range(16)])

        fn_c2, vs, vi = rnd_id("fn"), rnd_id("s"), rnd_id("i")
        cont2_fn, _ = _exec_fresh(
            f"def {fn_c2}(n):\n"
            f"    {vs} = 0\n"
            f"    for {vi} in range(n):\n"
            f"        if {vi} % 2 == 0:\n"
            f"            continue\n"
            f"        if {vi} % 5 == 0:\n"
            f"            continue\n"
            f"        if {vi} > 40:\n"
            f"            break\n"
            f"        {vs} += {vi}\n"
            f"    return {vs}\n",
            fn_c2,
        )
        verify_batch("for_range_multi_continue_break", cont2_fn, [(rng.randint(1, 64),) for _ in range(16)])

        fn_nest, vs, vi, vj = rnd_id("fn"), rnd_id("s"), rnd_id("i"), rnd_id("j")
        nest_fn, _ = _exec_fresh(
            f"def {fn_nest}(m, k):\n"
            f"    {vs} = 0\n"
            f"    for {vi} in range(m):\n"
            f"        if {vi} % 3 == 0:\n"
            f"            continue\n"
            f"        for {vj} in range(k):\n"
            f"            if {vj} & 1:\n"
            f"                continue\n"
            f"            {vs} += {vi} + {vj}\n"
            f"    return {vs}\n",
            fn_nest,
        )
        verify_batch(
            "for_range_nested_continue",
            nest_fn,
            [(rng.randint(1, 16), rng.randint(1, 16)) for _ in range(16)],
        )

        # 4. IEEE -0.0 and NaN
        fn_fp, vt, vi = rnd_id("fn"), rnd_id("t"), rnd_id("i")
        fp_fn, _ = _exec_fresh(
            f"def {fn_fp}(n, x):\n"
            f"    {vt} = x\n"
            f"    for {vi} in range(n):\n"
            f"        if x < {vi}:\n"
            f"            {vt} = {vt} + 0.0\n"
            f"        else:\n"
            f"            {vt} = {vt} + (-0.0)\n"
            f"    return {vt}\n",
            fn_fp,
        )
        fp_args = [(8, -0.0 if i % 3 == 0 else (float("nan") if i % 3 == 1 else 0.5)) for i in range(12)]
        verify_batch("ieee_signed_zero_nan", fp_fn, fp_args, require_compiled=False)

        # 5. bool vs int identity and >2^53 mixed comparison precision
        fn_bool, vx = rnd_id("fn"), rnd_id("x")
        bool_fn, _ = _exec_fresh(
            f"def {fn_bool}({vx}):\n"
            f"    return {vx} == 1\n",
            fn_bool,
        )
        verify_batch(
            "bool_vs_int",
            bool_fn,
            [(True,), (False,), (1,), (0,), (2,), (1.0,), (True,), (0,), (1,), (False,)],
            require_compiled=False,
        )
        fn_prec, vx, vy = rnd_id("fn"), rnd_id("x"), rnd_id("y")
        prec_fn, _ = _exec_fresh(
            f"def {fn_prec}({vx}, {vy}):\n"
            f"    return ({vx} == {vy}, {vx} < {vy}, {vx} > {vy})\n",
            fn_prec,
        )
        big_i = (1 << 53) + 1
        big_f = float(1 << 53)
        verify_batch(
            "mixed_2p53_precision",
            prec_fn,
            [(big_i, big_f), (big_f, big_i), (big_i, big_i), (big_i - 1, big_f)] * 3,
            require_compiled=False,
        )

        # 6. Watcher invalidation on mutated module global
        g_name = rnd_id("g_mul")
        fn_g, vs, vi = rnd_id("fn"), rnd_id("s"), rnd_id("i")
        init_mul = rng.randint(2, 7)
        new_mul = init_mul + rng.randint(10, 20)
        watch_fn, watch_ns = _exec_fresh(
            f"def {fn_g}(n):\n"
            f"    {vs} = 0\n"
            f"    for {vi} in range(n):\n"
            f"        {vs} += {vi} * {g_name}\n"
            f"    return {vs}\n",
            fn_g,
            {g_name: init_mul},
        )
        for _ in range(5):
            with v16.disabled():
                exp0 = watch_fn(32)
            self.assertEqual(watch_fn(32), exp0)
        watch_ns[g_name] = new_mul
        with v16.disabled():
            exp1 = watch_fn(32)
        got1 = watch_fn(32)
        self.assertEqual(got1, exp1, f"seed={seed} stale global after watcher invalidation")

    def test_leaderboard_target_witnesses(self) -> None:
        # Positive lifetime counters include warmup and must not themselves be credited.
        warm = dict(compiled=True, native_ok_returns=7, stock_fallbacks=3, deopt_exits=2)
        clean = dict(warm, native_ok_returns=8)
        cold = dict(warm, compiled=False)
        for after, native, partial, legacy in (
            ([], 0, False, False),
            ([warm], 0, False, False),
            ([clean], 1, False, True),
            ([clean, dict(clean, native_ok_returns=27)], 2, False, True),
            ([cold, clean], 1, True, True),
            ([clean, warm, clean], 2, True, True),
            ([clean, dict(clean, compiled=False)], 1, True, True),
            ([warm, dict(clean, compiled=False)], 0, True, True),
            ([warm, dict(clean, compiled=False, stock_fallbacks=4)], 0, True, False),
            ([dict(clean, compiled=False, deopt_exits=3)], 0, True, False),
            ([clean, dict(clean, stock_fallbacks=4)], 1, True, False),
            ([dict(clean, deopt_exits=3), clean], 1, True, False),
            ([dict(clean, stock_fallbacks=2)], 0, True, True),
            ([dict(clean, deopt_exits=1), dict(clean, deopt_exits=3)], 0, True, False),
        ):
            with self.subTest(after=after):
                targets = [lambda: None for _ in after]  # distinct functions, same qualname
                row = honest_leaderboard._target_coverage(targets, [warm] * len(after), after)
                self.assertEqual(row["target_count"], len(after))
                self.assertEqual(row["native_target_count"], native)
                self.assertEqual(row["truly_native"], bool(after) and native == len(after))
                self.assertEqual(row["partial_native"], partial)
                exits = any(s["stock_fallbacks"] > 3 or s["deopt_exits"] > 2 for s in after)
                self.assertEqual(row["mixed_native"], partial and exits)
                self.assertEqual(row["legacy_participation"], legacy)
        with self.assertRaises(ValueError):
            honest_leaderboard._target_coverage([lambda: None], [warm], [])

    def test_leaderboard_aggregate_regression(self) -> None:
        """Replay a0f4417 by witness shape, without freezing future engine coverage."""
        lb = honest_leaderboard
        cold = dict(compiled=False, native_ok_returns=0, stock_fallbacks=0, deopt_exits=0)
        hot = dict(cold, compiled=True, native_ok_returns=2)
        mixed = dict(hot, stock_fallbacks=1)
        shapes = (
            [[hot]] * 5 + [[cold]] * 2,
            [[cold, hot], [cold, hot, cold], [cold, mixed]] + [[cold]] * 30,
            [[cold, hot], [cold, hot, cold, cold]] + [[cold]] * 12,
        )
        cases, snapshots, times = [], [], []
        module = SimpleNamespace(
            prepare=lambda case, seed: lambda seq: seq,
            hot_targets=lambda case, fn: case.targets,
        )
        modules = {}
        for (tier, ops), group in zip(lb.TIERS, shapes, strict=True):
            op = next(iter(ops))
            modules[f"suites.{op}"] = module
            for idx, after in enumerate(group):
                cases.append(SimpleNamespace(
                    id=f"{tier}/{idx}", operation=op, lane="py315", pr=True, execution="serial",
                    targets=[lambda: None for _ in after],
                ))
                snapshots.extend(([cold] * len(after), after))
                # Keep unwitnessed cases in the denominator: only participating cases speed up.
                times.extend((0, 1, 0, 4 if any(s["compiled"] for s in after) else 2, 0, 2))
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(lb, "CASES", cases),
            mock.patch.object(lb, "_snapshot_targets", side_effect=snapshots),
            mock.patch.object(time, "perf_counter_ns", side_effect=times),
        ):
            report = lb.run_leaderboard(quick=True, repeats=2)
        self.assertEqual(report["schema"], "v16.honest_leaderboard.v2")
        keys = ("native_count", "partial_native_count", "legacy_participation_count")
        self.assertEqual([tuple(t[k] for k in keys) for t in report["tiers"]], [(5, 0, 5), (0, 3, 2), (0, 2, 2)])
        self.assertEqual(tuple(report[k] for k in keys), (5, 5, 9))
        self.assertEqual((report["total_cases"], report["native_pct"]), (54, 9.26))
        self.assertEqual(report["mixed_native_count"], 1)
        for tier, faster in zip(report["tiers"], (5, 3, 2), strict=True):
            self.assertAlmostEqual(tier["geomean_speedup"], 2 ** (faster / tier["cases"]), places=4)
        self.assertAlmostEqual(report["overall_geomean_speedup"], 2 ** (10 / 54), places=4)
        table = io.StringIO()
        with redirect_stdout(table):
            lb._print_table(report)
        self.assertIn("all_targets_witnessed=5/54", table.getvalue())
        self.assertIn("partial=5/54 (mixed=1)", table.getvalue())
        self.assertRegex(table.getvalue(), rf"{lb.TIERS[1][0]}/2\s+M\s+0/2\b")
        self.assertIn("legacy_participation=9/54", table.getvalue())
        self.assertRegex(table.getvalue(), rf"{lb.TIERS[1][0]}/0\s+P\s+1/2\b")

        # Exercise both sides of the historical gate independently of policy calibration.
        tier = lb.TIERS[1][0]
        spec = dict(min_native_count=2, min_geomean_speedup=1.0)
        ratchet = dict(tiers={tier: spec}, overall=dict(spec, min_native_count=9))
        for mode in ("strict", "refactor"):
            with self.subTest(mode=mode):
                self.assertEqual(lb.check_ratchet(report, ratchet, mode_override=mode), ([], [], mode))
                raised = dict(tiers={tier: dict(spec, min_native_count=3)}, overall=dict(spec, min_native_count=10))
                failures, warnings, _ = lb.check_ratchet(report, raised, mode_override=mode)
                self.assertEqual(len(failures), 2, failures)
                self.assertIn("legacy_participation_count 2", failures[0])
                self.assertIn("legacy_participation_count 9", failures[1])
                self.assertEqual(warnings, [])
                slow = dict(report, overall_geomean_speedup=0.99)
                failures, warnings, _ = lb.check_ratchet(slow, ratchet, mode_override=mode)
                self.assertEqual((len(failures), len(warnings)), (1, 0) if mode == "strict" else (0, 1))
        archived = dict(schema="v16.honest_leaderboard.v1", tiers=[], native_count=9, overall_geomean_speedup=1.0)
        self.assertEqual(lb.check_ratchet(archived, {"overall": ratchet["overall"]}), ([], [], "strict"))
        missing = dict(archived, schema=report["schema"])
        failures, _, _ = lb.check_ratchet(missing, {"overall": ratchet["overall"]})
        self.assertIn("missing participation metric", failures[0])

        output = io.StringIO()
        with (
            mock.patch.object(lb, "run_leaderboard", return_value=report),
            mock.patch.object(sys, "argv", ["leaderboard", "--json", "--check-ratchet"]),
            mock.patch.object(Path, "read_text", return_value=json.dumps(ratchet)),
            redirect_stdout(output),
        ):
            self.assertEqual(lb.main(), 0)
        data = json.loads(output.getvalue())
        self.assertEqual(data["ratchet"]["min_native_count_metric"], "legacy_participation_count")
        self.assertEqual(data["native_count"], 5)
        self.assertFalse(data["tiers"][1]["results"][0]["truly_native"], data["tiers"][1]["results"][0])

    def test_ratchet_rejects_bad_numerics(self) -> None:
        """Reject bool, NaN, Inf, non-int counts, and negative floors in both modes."""
        tier = honest_leaderboard.TIERS[1][0]
        base_tier = {
            "tier": tier,
            "legacy_participation_count": 2,
            "geomean_speedup": 1.25,
        }
        base_report = {
            "schema": "v16.honest_leaderboard.v2",
            "tiers": [base_tier],
            "legacy_participation_count": 9,
            "overall_geomean_speedup": 1.25,
        }
        base_spec = {"min_native_count": 2, "min_geomean_speedup": 1.0}
        base_ratchet = {
            "phase": "diet",
            "tiers": {tier: dict(base_spec)},
            "overall": {"min_native_count": 9, "min_geomean_speedup": 1.0},
        }
        bad_speed_obs = (float("nan"), float("inf"), float("-inf"), True, False, 0, -1.0, "1.5", None)
        bad_speed_floor = (float("nan"), float("inf"), float("-inf"), True, False, -0.1, "1.0", None)
        bad_counts = (True, False, 2.0, 2.5, -1, "2", None)
        for mode in ("strict", "refactor"):
            for scope in ("tier", "overall"):
                for val in bad_speed_obs:
                    rep = json.loads(json.dumps(base_report))
                    if scope == "tier":
                        rep["tiers"][0]["geomean_speedup"] = val
                    else:
                        rep["overall_geomean_speedup"] = val
                    fails, warns, _ = honest_leaderboard.check_ratchet(rep, base_ratchet, mode_override=mode)
                    with self.subTest(kind="speed_obs", mode=mode, scope=scope, val=repr(val)):
                        self.assertEqual((len(fails), len(warns)), (1, 0), (fails, warns))
                for val in bad_speed_floor:
                    rat = json.loads(json.dumps(base_ratchet))
                    target = rat["tiers"][tier] if scope == "tier" else rat["overall"]
                    target["min_geomean_speedup"] = val
                    fails, warns, _ = honest_leaderboard.check_ratchet(base_report, rat, mode_override=mode)
                    with self.subTest(kind="speed_floor", mode=mode, scope=scope, val=repr(val)):
                        self.assertEqual((len(fails), len(warns)), (1, 0), (fails, warns))
                for field, target_kind in (("legacy_participation_count", "obs"), ("min_native_count", "floor")):
                    for val in bad_counts:
                        rep = json.loads(json.dumps(base_report))
                        rat = json.loads(json.dumps(base_ratchet))
                        if target_kind == "obs":
                            if scope == "tier":
                                rep["tiers"][0][field] = val
                            else:
                                rep[field] = val
                        else:
                            (rat["tiers"][tier] if scope == "tier" else rat["overall"])[field] = val
                        fails, warns, _ = honest_leaderboard.check_ratchet(rep, rat, mode_override=mode)
                        with self.subTest(kind=f"{target_kind}_{field}", mode=mode, scope=scope, val=repr(val)):
                            self.assertEqual((len(fails), len(warns)), (1, 0), (fails, warns))
            # Finite slowdown warns only in refactor mode, failing in strict mode.
            slow = json.loads(json.dumps(base_report))
            slow["overall_geomean_speedup"] = 0.99
            fails, warns, _ = honest_leaderboard.check_ratchet(slow, base_ratchet, mode_override=mode)
            self.assertEqual((len(fails), len(warns)), (1, 0) if mode == "strict" else (0, 1))

    def test_leaderboard_tail_and_blockers(self) -> None:
        """Worst-5 tail floor enforces hard fail in refactor mode; blockers cluster opcodes."""
        # Unsorted rows: slowest case sits past index 5; native case has largest cpython_ns.
        specs = (
            ("c_fast", 2.0, 1200.0, 600.0, True),
            ("c_v16_hi", 1.1, 200.0, 999.0, False),
            ("c_mid", 0.9, 500.0, 550.0, False),
            ("c_cpy_hi", 1.4, 900.0, 640.0, False),
            ("c_ok", 1.2, 300.0, 250.0, False),
            ("c_low2", 0.7, 700.0, 1000.0, False),
            ("c_slowest", 0.35, 400.0, 1140.0, False),
        )
        rows = [
            {
                "id": f"suite/{name}/pr_core@serial",
                "speedup": sp,
                "cpython_ns": cpy,
                "v16_ns": v16_t,
                "truly_native": nat,
                "native_target_count": 1 if nat else 0,
                "target_count": 1,
                "blockers": [] if nat else (["BINARY_OP[[]]", "STORE_SUBSCR"] if idx % 2 else ["BINARY_OP[[]]"]),
                "repro": f"uv run --no-sync python bench/tools/honest_leaderboard.py --case suite/{name}/pr_core@serial --seed 42 --repeats 2",
            }
            for idx, (name, sp, cpy, v16_t, nat) in enumerate(specs)
        ]
        summary = honest_leaderboard._build_tail_and_attribution(rows)
        self.assertEqual(
            [r["id"].split("/")[1] for r in summary["worst_5_slowdowns"]],
            ["c_slowest", "c_low2", "c_mid", "c_v16_hi", "c_ok"],
        )
        self.assertEqual(
            [r["id"].split("/")[1] for r in summary["top_5_missed_stock_time"]],
            ["c_cpy_hi", "c_low2", "c_mid", "c_slowest", "c_ok"],
        )
        self.assertEqual(summary["blocker_clusters"][0]["blocker"], "BINARY_OP[[]]")
        self.assertEqual(summary["blocker_clusters"][0]["case_count"], 6)
        self.assertEqual(summary["blocker_clusters"][1]["blocker"], "STORE_SUBSCR")

        # Hard floor on min_tail_speedup must FAIL (never warn) even in refactor mode.
        rep = {
            "schema": "v16.honest_leaderboard.v2",
            "tiers": [{"tier": "tier1_scalar_math", "results": rows}],
            "legacy_participation_count": 1,
            "overall_geomean_speedup": 1.5,
            **summary,
        }
        rat = {"phase": "diet", "overall": {"min_native_count": 1, "min_geomean_speedup": 1.0}, "min_tail_speedup": 0.75}
        for mode in ("strict", "refactor"):
            fails, warns, _ = honest_leaderboard.check_ratchet(rep, rat, mode_override=mode)
            self.assertEqual((len(fails), len(warns)), (1, 0), (mode, fails, warns))
            self.assertIn("c_slowest", fails[0])
            self.assertIn("min_tail_speedup", fails[0])

        # All->1.0 report proves 1.0 passes while invalid min_tail_speedup (incl. True, 0.0) fails specifically.
        ok_rows = [
            {
                "id": f"suite/ok_{i}/pr_core@serial",
                "speedup": 1.05 + i * 0.05,
                "cpython_ns": 100.0,
                "v16_ns": 90.0,
                "truly_native": True,
                "native_target_count": 1,
                "target_count": 1,
                "blockers": [],
                "repro": "r",
            }
            for i in range(6)
        ]
        ok_rep = {
            "schema": "v16.honest_leaderboard.v2",
            "tiers": [{"tier": "tier1_scalar_math", "results": ok_rows}],
            "legacy_participation_count": 6,
            "overall_geomean_speedup": 1.5,
            **honest_leaderboard._build_tail_and_attribution(ok_rows),
        }
        ok_rat = {"phase": "diet", "overall": {"min_native_count": 1, "min_geomean_speedup": 1.0}, "min_tail_speedup": 1.0}
        for mode in ("strict", "refactor"):
            self.assertEqual(honest_leaderboard.check_ratchet(ok_rep, ok_rat, mode_override=mode), ([], [], mode))
            for bad in (float("nan"), float("inf"), True, False, 0.0, -0.1):
                fails, warns, _ = honest_leaderboard.check_ratchet(
                    ok_rep, dict(ok_rat, min_tail_speedup=bad), mode_override=mode
                )
                self.assertEqual((len(fails), len(warns)), (1, 0), (mode, bad, fails, warns))
                self.assertIn("invalid min_tail_speedup", fails[0])
            # Invalid speedup both inside top-5 (index 0) and outside top-5 (index 5) must fail.
            for bad_idx in (0, 5):
                for bad_sp in (True, float("nan"), 0.0):
                    mut_rows = [dict(r) for r in ok_rows]
                    mut_rows[bad_idx]["speedup"] = bad_sp
                    mut_rep = dict(ok_rep, tiers=[{"tier": "tier1_scalar_math", "results": mut_rows}])
                    with self.subTest(mode=mode, idx=bad_idx, bad_sp=repr(bad_sp)):
                        fails, warns, _ = honest_leaderboard.check_ratchet(mut_rep, ok_rat, mode_override=mode)
                        self.assertEqual((len(fails), len(warns)), (1, 0), (fails, warns))
                        self.assertIn("invalid case speedup", fails[0])
                        self.assertIn(f"ok_{bad_idx}", fails[0])

        empty_rep = dict(ok_rep, tiers=[], worst_5_slowdowns=[])
        fails, warns, _ = honest_leaderboard.check_ratchet(empty_rep, ok_rat, mode_override="refactor")
        self.assertEqual((len(fails), len(warns)), (1, 0), (fails, warns))
        self.assertIn("missing case-level speedup data", fails[0])

        # Complete two-tier report passes before dropping/truncating results or removing a whole tier,
        # while summary-only reports (no tier results anywhere) still enforce worst_5_slowdowns.
        t0_ok = dict(ok_rows[0], id="suite/t0_fast/pr_core@serial", speedup=1.20)
        t1_ok = dict(ok_rows[1], id="suite/t1_ok/pr_core@serial", speedup=1.05)
        t1_slow = dict(ok_rows[1], id="suite/t1_slow/pr_core@serial", speedup=0.50)
        tail_rat = {"phase": "diet", "overall": {"min_native_count": 1, "min_geomean_speedup": 1.0}, "min_tail_speedup": 0.75}
        for mode in ("strict", "refactor"):
            complete_rep = dict(
                ok_rep,
                total_cases=2,
                tiers=[{"tier": "t0", "cases": 1, "results": [t0_ok]}, {"tier": "t1", "cases": 1, "results": [t1_ok]}],
                worst_5_slowdowns=[t1_ok, t0_ok],
            )
            self.assertEqual(honest_leaderboard.check_ratchet(complete_rep, tail_rat, mode_override=mode), ([], [], mode))
            for drop_tier in (0, 1):
                tiers_partial = [
                    {"tier": "t0", "cases": 1, **({} if drop_tier == 0 else {"results": [t0_ok]})},
                    {"tier": "t1", "cases": 1, **({} if drop_tier == 1 else {"results": [t1_slow]})},
                ]
                partial_rep = dict(complete_rep, tiers=tiers_partial, worst_5_slowdowns=[t1_slow])
                fails, warns, _ = honest_leaderboard.check_ratchet(partial_rep, tail_rat, mode_override=mode)
                self.assertEqual((len(fails), len(warns)), (1, 0), (mode, drop_tier, fails, warns))
                self.assertIn("incomplete tier results", fails[0])
            for keep_tier in (0, 1):
                dropped_rep = dict(
                    complete_rep,
                    tiers=[complete_rep["tiers"][keep_tier]],
                    worst_5_slowdowns=[t1_slow],
                )
                fails, warns, _ = honest_leaderboard.check_ratchet(dropped_rep, tail_rat, mode_override=mode)
                self.assertEqual((len(fails), len(warns)), (1, 0), (mode, keep_tier, fails, warns))
                self.assertIn("incomplete tier results", fails[0])
            short_rep = dict(complete_rep, total_cases=2, tiers=[{"tier": "t0", "cases": 2, "results": [t0_ok]}], worst_5_slowdowns=[t1_slow])
            fails, warns, _ = honest_leaderboard.check_ratchet(short_rep, tail_rat, mode_override=mode)
            self.assertEqual((len(fails), len(warns)), (1, 0), (mode, fails, warns))
            self.assertIn("incomplete tier results", fails[0])
            for bad_tiers in (
                [{"tier": "t0", "cases": 2, "results": [t0_ok]}],
                [{"tier": "t0", "cases": 1}, {"tier": "t1", "cases": 1, "results": [t1_slow]}],
            ):
                no_total_rep = dict(complete_rep, tiers=bad_tiers, worst_5_slowdowns=[t1_slow])
                no_total_rep.pop("total_cases")
                fails, warns, _ = honest_leaderboard.check_ratchet(no_total_rep, tail_rat, mode_override=mode)
                self.assertEqual((len(fails), len(warns)), (1, 0), (mode, bad_tiers, fails, warns))
                self.assertIn("incomplete tier results", fails[0])
            summary_only_rep = dict(complete_rep, tiers=[{"tier": "t0", "cases": 1}, {"tier": "t1", "cases": 1}], worst_5_slowdowns=[t1_slow])
            fails, warns, _ = honest_leaderboard.check_ratchet(summary_only_rep, tail_rat, mode_override=mode)
            self.assertEqual((len(fails), len(warns)), (1, 0), (mode, fails, warns))
            self.assertIn("t1_slow", fails[0])

        # Out-of-tier --case IDs, bad --repeats, and --case + --check-ratchet must fail loudly.
        with self.assertRaisesRegex(ValueError, "unknown tiered py315 serial PR case_id"):
            honest_leaderboard.run_leaderboard(case_id="zero_tax_lifecycle/uncompiled_leaf_exact/pr_core@serial")
        for bad_rep in (0, -1, True):
            with self.assertRaisesRegex(ValueError, "repeats must be a positive int"):
                honest_leaderboard.run_leaderboard(repeats=bad_rep)  # type: ignore[arg-type]
        for bad_cli_rep in ("0", "-1"):
            err_buf = io.StringIO()
            with mock.patch.object(sys, "argv", ["leaderboard", "--repeats", bad_cli_rep]):
                with redirect_stderr(err_buf), self.assertRaises(SystemExit) as cm:
                    honest_leaderboard.main()
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("--repeats must be >= 1", err_buf.getvalue())
        valid_case = "scalar_algebra/libm_frame_pure/pr_core@serial"
        err_buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["leaderboard", "--case", valid_case, "--check-ratchet"]):
            with redirect_stderr(err_buf), self.assertRaises(SystemExit) as cm:
                honest_leaderboard.main()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("cannot be combined with --check-ratchet", err_buf.getvalue())

        seen_calls: list[tuple[str, int, int | None]] = []
        orig_measure = honest_leaderboard._measure_case

        def spy_measure(v16_mod: Any, case: Any, seed: int, repeats: int | None, quick: bool) -> dict[str, Any]:
            seen_calls.append((case.id, seed, repeats))
            return orig_measure(v16_mod, case, seed, repeats, quick)

        out_buf = io.StringIO()
        with (
            mock.patch.object(honest_leaderboard, "_measure_case", side_effect=spy_measure),
            mock.patch.object(sys, "argv", ["leaderboard", "--case", valid_case, "--seed", "17", "--repeats", "2", "--json"]),
            redirect_stdout(out_buf),
        ):
            rc = honest_leaderboard.main()
        self.assertEqual(rc, 0)
        payload = json.loads(out_buf.getvalue())
        self.assertEqual(payload["total_cases"], 1)
        self.assertEqual(payload["seed"], 17)
        self.assertEqual(payload["tiers"][0]["results"][0]["id"], valid_case)
        self.assertEqual(seen_calls, [(valid_case, 17, 2)])

        # Bytecode extractor identifies Python 3.15 subscript opcodes.
        def sub_fn(xs: list[int]) -> int:
            xs[0] = xs[1]
            return xs[0]

        blockers = honest_leaderboard._extract_blockers([sub_fn], [{"truly_native": False}])
        self.assertIn("BINARY_OP[[]]", blockers)
        self.assertIn("STORE_SUBSCR", blockers)

    def test_gate5_antitoy_metamorphic_and_wx_traps(self) -> None:
        # 1. honest_leaderboard must reject partial-fallback and deopt-exiting targets as truly_native.
        self.assertFalse(
            honest_leaderboard.is_truly_native(
                compiled=True,
                native_ok_returns=400,
                stock_fallbacks=400,
                deopt_exits=0,
            ),
            "50%-fallback target must NOT be credited as truly_native",
        )
        self.assertFalse(
            honest_leaderboard.is_truly_native(
                compiled=True,
                native_ok_returns=400,
                stock_fallbacks=0,
                deopt_exits=1,
            ),
            "deopt-exiting target must NOT be credited as truly_native",
        )
        self.assertTrue(
            honest_leaderboard.is_truly_native(
                compiled=True,
                native_ok_returns=400,
                stock_fallbacks=0,
                deopt_exits=0,
            )
        )

        # 2. Metamorphic dual-ISA dry_run: multi-local random-named function emits non-empty zero-NOP asm.
        v16.enable(warmup=2)
        fn_m = f"meta_{secrets.token_hex(5)}"
        v_acc = f"acc_{secrets.token_hex(4)}"
        v_tmp = f"tmp_{secrets.token_hex(4)}"
        v_idx = f"idx_{secrets.token_hex(4)}"
        v_ext = f"ext_{secrets.token_hex(4)}"
        meta_fn, _ = _exec_fresh(
            f"def {fn_m}(n, bias):\n"
            f"    {v_acc} = bias\n"
            f"    {v_ext} = 3\n"
            f"    for {v_idx} in range(n):\n"
            f"        {v_tmp} = ({v_idx} * {v_ext}) ^ 5\n"
            f"        {v_acc} = {v_acc} + {v_tmp}\n"
            f"    return {v_acc}\n",
            fn_m,
        )
        for _ in range(4):
            meta_fn(24, 7)
        info = v16.inspect(meta_fn)
        self.assertTrue(info["compiled"])
        self.assertGreater(info["native_ok_returns"], 0)
        self.assertEqual(info["stock_fallbacks"], 0)
        dr = _assert_zero_nop_dry_run(meta_fn, (24, 7), "gate5_metamorphic")
        self.assertEqual(dr["arm64"]["ok"], dr["x86_64"]["ok"])

        # 3. Mechanical W^X enforcement: zero rwxp mappings on Linux after JIT compilation.
        if sys.platform.startswith("linux"):
            maps_path = Path("/proc/self/maps")
            rwx_lines = [
                ln for ln in maps_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(ln.split()) >= 2 and ln.split()[1] == "rwxp"
            ]
            self.assertEqual(rwx_lines, [], f"Found forbidden rwxp JIT mappings: {rwx_lines[:5]}")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestAntiCheatGates)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
