# SPDX-License-Identifier: MIT
"""End-to-end subprocess tests for the `v16` CLI, observability flags, and subcommands."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import unittest

from _witness import assert_counter_deltas, assert_native_witness

_HOT_SNIPPET = textwrap.dedent(
    """\
    def hot(n: int) -> int:
        acc = 0
        for i in range(n):
            acc += i
        return acc

    out = 0
    for _ in range(16):
        out = hot(20)
    print(f"OUT={out}")
    """
)


_PROBE_HELPERS = textwrap.dedent(
    """\
    def require_eq(label, got, expected):
        if type(got) is not type(expected) or got != expected:
            raise RuntimeError(
                f"{label}: actual={got!r} ({type(got).__name__}) != "
                f"expected={expected!r} ({type(expected).__name__})"
            )
    """
)


def _v16_cmd(*args: str) -> list[str]:
    v16_bin = pathlib.Path(sys.executable).with_name("v16")
    if v16_bin.is_file():
        return [str(v16_bin), *args]
    return [sys.executable, "-m", "v16", *args]


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in ("PYTHONPATH", "V16", "V16_TYPE_HINTS", "V16_PARALLEL_LOOPS"):
        env.pop(key, None)
    return env


def _run_v16(
    *args: str, cwd: str | None = None, timeout: float = 30.0
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _v16_cmd(*args),
        cwd=cwd,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class TestV16Cli(unittest.TestCase):
    def test_help_omits_internal_knobs(self) -> None:
        cp = _run_v16("--help")
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual(cp.stderr, "")
        for hidden in ("--warmup", "--type-hints", "--parallel-loops"):
            self.assertNotIn(hidden, cp.stdout)
        for documented in ("--stats", "--inspect", "--json", "inspect", "bisect"):
            self.assertIn(documented, cp.stdout)

        bad_knob = _run_v16("--warmup=2", "-c", "print('nope')")
        self.assertEqual(bad_knob.returncode, 2)
        self.assertEqual(bad_knob.stdout, "")
        self.assertIn("unknown option", bad_knob.stderr)

        bad_json = _run_v16("--json", "-c", "print('nope')")
        self.assertEqual(bad_json.returncode, 2)
        self.assertEqual(bad_json.stdout, "")
        self.assertIn("--json requires --stats or --inspect", bad_json.stderr)

    def test_stats_json_and_human_leave_stdout_pure(self) -> None:
        cp = _run_v16("--stats", "--json", "-c", _HOT_SNIPPET)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual(cp.stdout, "OUT=190\n")

        payload = json.loads(cp.stderr)
        self.assertEqual(payload["schema"], "v16.cli.report.v1")
        self.assertGreater(payload["stats"]["native_calls"], 0, payload)
        self.assertGreaterEqual(payload["stats"]["compiled_functions"], 1, payload)
        self.assertGreater(payload["memory"]["code_bytes"], 0, payload)
        self.assertGreaterEqual(payload["memory"]["active_units"], 1, payload)
        self.assertEqual(
            payload["stats"]["tracked_functions"],
            payload["memory"]["tracked_functions"],
            payload,
        )

        cp_human = _run_v16("--stats", "-c", _HOT_SNIPPET)
        self.assertEqual(cp_human.returncode, 0, cp_human.stderr)
        self.assertEqual(cp_human.stdout, "OUT=190\n")
        self.assertIn("[v16] stats", cp_human.stderr)
        self.assertIn("[v16] memory", cp_human.stderr)

    def test_inspect_json_native_witness(self) -> None:
        cp_bare = _run_v16("--inspect", "--json", "-c", _HOT_SNIPPET)
        self.assertEqual(cp_bare.returncode, 0, cp_bare.stderr)
        self.assertEqual(cp_bare.stdout, "OUT=190\n")

        bare_data = json.loads(cp_bare.stderr)
        self.assertEqual(bare_data["schema"], "v16.cli.report.v1")
        self.assertIsInstance(bare_data["top_bailouts"], list)
        hot_units = [u for u in bare_data["compiled_units"] if u["qualname"] == "hot"]
        self.assertEqual(len(hot_units), 1, bare_data)
        assert_native_witness(self, hot_units[0], min_calls=1, label="cli --inspect")

        cp_target = _run_v16("--inspect=hot", "--json", "-c", _HOT_SNIPPET)
        self.assertEqual(cp_target.returncode, 0, cp_target.stderr)
        self.assertEqual(cp_target.stdout, "OUT=190\n")

        target_data = json.loads(cp_target.stderr)
        self.assertEqual(target_data["schema"], "v16.cli.report.v1")
        self.assertEqual(target_data["missing"], [])
        self.assertEqual(len(target_data["inspect"]), 1, target_data)
        hot_entry = target_data["inspect"][0]
        self.assertEqual(hot_entry["qualname"], "hot")
        self.assertEqual(hot_entry["source"], "live")
        self.assertEqual(hot_entry["schema"], "v16.inspect.v2")
        assert_native_witness(self, hot_entry, min_calls=1, label="cli --inspect=hot")

        cp_human = _run_v16("--inspect", "-c", _HOT_SNIPPET)
        self.assertEqual(cp_human.returncode, 0, cp_human.stderr)
        self.assertEqual(cp_human.stdout, "OUT=190\n")
        self.assertIn("[v16] compiled_units", cp_human.stderr)
        self.assertIn("hot", cp_human.stderr)

    def test_stats_inspect_and_sys_exit(self) -> None:
        script_code = textwrap.dedent(
            """\
            import sys

            def worker(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i * 2
                return s

            acc = 0
            for _ in range(16):
                acc = worker(15)
            print(f"WORKER={acc}")
            sys.exit(0)
            """
        )
        mod_code = textwrap.dedent(
            """\
            def mod_hot(n: int) -> int:
                total = 0
                for i in range(n):
                    total += i + 1
                return total

            if __name__ == "__main__":
                res = 0
                for _ in range(16):
                    res = mod_hot(12)
                print(f"MOD={res}")
            """
        )
        with tempfile.TemporaryDirectory(prefix="v16_cli_test_") as tmpdir:
            script_path = pathlib.Path(tmpdir) / "run_worker.py"
            script_path.write_text(script_code, encoding="utf-8")
            cp_exit = _run_v16("--stats", "--inspect=worker,absent_fn", "--json", str(script_path))

            mod_path = pathlib.Path(tmpdir) / "run_mod_cli.py"
            mod_path.write_text(mod_code, encoding="utf-8")
            cp_mod = _run_v16(
                "--stats", "--inspect=mod_hot", "--json", "-m", "run_mod_cli", cwd=tmpdir
            )

        self.assertEqual(cp_exit.returncode, 0, cp_exit.stderr)
        self.assertEqual(cp_exit.stdout, "WORKER=210\n")
        exit_payload = json.loads(cp_exit.stderr)
        self.assertGreater(exit_payload["stats"]["native_calls"], 0, exit_payload)
        self.assertEqual(exit_payload["missing"], ["absent_fn"])
        self.assertEqual(len(exit_payload["inspect"]), 1, exit_payload)
        worker_entry = exit_payload["inspect"][0]
        self.assertEqual(worker_entry["source"], "unit")
        self.assertEqual(worker_entry["qualname"], "worker")
        assert_native_witness(self, worker_entry, min_calls=1, label="cli --inspect=worker")

        self.assertEqual(cp_mod.returncode, 0, cp_mod.stderr)
        self.assertEqual(cp_mod.stdout, "MOD=78\n")
        mod_payload = json.loads(cp_mod.stderr)
        self.assertGreater(mod_payload["stats"]["native_calls"], 0, mod_payload)
        self.assertEqual(mod_payload["missing"], [])
        self.assertEqual(len(mod_payload["inspect"]), 1, mod_payload)
        mod_entry = mod_payload["inspect"][0]
        self.assertEqual(mod_entry["source"], "live")
        self.assertEqual(mod_entry["qualname"], "mod_hot")
        assert_native_witness(self, mod_entry, min_calls=1, label="cli -m --inspect=mod_hot")

    def test_inspect_and_bisect_subcommands(self) -> None:
        mod_code = textwrap.dedent(
            """\
            def add_scaled(a: int, b: int) -> int:
                return a * 3 + b
            """
        )
        with tempfile.TemporaryDirectory(prefix="v16_cli_subcmd_") as tmpdir:
            mod_path = pathlib.Path(tmpdir) / "sample_cli_mod.py"
            mod_path.write_text(mod_code, encoding="utf-8")

            cp_ins = _run_v16(
                "inspect",
                "sample_cli_mod:add_scaled",
                "--args",
                "(4, 5)",
                "--json",
                cwd=tmpdir,
            )
            self.assertEqual(cp_ins.returncode, 0, cp_ins.stderr)
            self.assertEqual(cp_ins.stderr, "")
            snap = json.loads(cp_ins.stdout)
            self.assertEqual(snap["schema"], "v16.debug.snapshot.v1")
            self.assertTrue(snap["ok"], snap)
            self.assertEqual(snap["qualname"], "add_scaled")
            self.assertGreater(snap["arm64"]["code_bytes"], 0, snap)
            self.assertGreater(snap["x86_64"]["code_bytes"], 0, snap)

            cp_bis = _run_v16(
                "bisect",
                "--timeout",
                "30",
                "--json",
                "--",
                sys.executable,
                "-c",
                "print('bisect_ok')",
                cwd=tmpdir,
            )
            self.assertEqual(cp_bis.returncode, 0, cp_bis.stderr)
            bisect_res = json.loads(cp_bis.stdout)
            self.assertEqual(bisect_res["schema"], "v16.debug.bisect.v1")
            self.assertEqual(bisect_res["status"], "clean")

    def test_dash_c_binds_main_module(self) -> None:
        snippet = textwrap.dedent(
            """\
            from __future__ import annotations

            from dataclasses import dataclass
            import pickle
            import sys

            @dataclass
            class Point:
                x: int
                y: int

            def sum_points(n: int) -> int:
                acc = 0
                for i in range(n):
                    acc += i + 1
                return acc

            main_mod = sys.modules["__main__"]
            assert main_mod.__name__ == "__main__", main_mod.__name__
            assert getattr(main_mod, "Point", None) is Point
            p = Point(3, 4)
            assert pickle.loads(pickle.dumps(p)) == p

            out = 0
            for _ in range(16):
                out = sum_points(12)
            print(f"MAIN_OK={out}:{p.x},{p.y}")
            """
        )
        cp = _run_v16("--inspect=sum_points", "--json", "-c", snippet)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual(cp.stdout, "MAIN_OK=78:3,4\n")
        payload = json.loads(cp.stderr)
        self.assertEqual(payload["missing"], [])
        self.assertEqual(len(payload["inspect"]), 1, payload)
        assert_native_witness(self, payload["inspect"][0], min_calls=1, label="cli -c __main__")

    def test_env_options_valid_and_invalid(self) -> None:
        from v16._options import DEFAULT_WARMUP, parse_env_options

        for falsy in ("", "0", "false", "FALSE", "no", "off", "  Off "):
            self.assertIsNone(parse_env_options({"V16": falsy}), f"expected None for {falsy!r}")

        for truthy in ("true", "TRUE", "yes", "on", "  Yes  "):
            opts = parse_env_options({"V16": truthy})
            self.assertIsNotNone(opts, f"expected EnableOptions for {truthy!r}")
            assert opts is not None
            self.assertEqual(opts.warmup, DEFAULT_WARMUP)

        for num_str, expected in (("1", 1), ("2", 2), ("16", 16), ("00", 0)):
            opts = parse_env_options({"V16": num_str})
            self.assertIsNotNone(opts, f"expected EnableOptions for {num_str!r}")
            assert opts is not None
            self.assertEqual(opts.warmup, expected)

        for bad in ("-1", "abc", "1.5", "-0", "+2", "²"):
            with self.assertRaises(ValueError, msg=f"expected ValueError for V16={bad!r}"):
                parse_env_options({"V16": bad})

        for bad in ("-1", "abc", "1.5"):
            env = _clean_env()
            env["V16"] = bad
            cp = subprocess.run(
                [sys.executable, "-c", "import v16"],
                env=env,
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            self.assertNotEqual(cp.returncode, 0, f"expected failure for V16={bad!r}")
            self.assertIn("ValueError", cp.stderr)

        for raw, expected_enabled in (("1", "True"), ("true", "True"), ("0", "False")):
            env = _clean_env()
            env["V16"] = raw
            cp = subprocess.run(
                [sys.executable, "-c", "import v16; print(v16.is_enabled())"],
                env=env,
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            self.assertEqual(cp.returncode, 0, f"V16={raw!r}: {cp.stderr}")
            self.assertEqual(cp.stdout.strip(), expected_enabled)

    def test_compile_fuel_bijection_recovery(self) -> None:
        probe_script = _PROBE_HELPERS + textwrap.dedent(
            """\
            import json
            import v16
            import v16.debug

            v16.enable(warmup=1)

            UNKNOWN_CALL = len

            def bad_a(x: int) -> int:
                return UNKNOWN_CALL((x,))

            def bad_b(x: int) -> int:
                return UNKNOWN_CALL((x, x))

            def good_1(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i
                return s

            def good_2(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i * 2
                return s

            def good_3(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i * 3
                return s

            for idx in range(4):
                require_eq(f"bad_a(3) iter={idx}", bad_a(3), 1)
                require_eq(f"bad_b(3) iter={idx}", bad_b(3), 2)
                require_eq(f"good_1(6) iter={idx}", good_1(6), 15)
                require_eq(f"good_2(6) iter={idx}", good_2(6), 30)
                require_eq(f"good_3(6) iter={idx}", good_3(6), 45)

            require_eq("compile(good_3) exhausted", v16._v16.compile(good_3), False)
            require_eq("call(good_3, 6) exhausted", v16._v16.call(good_3, 6), 45)
            before_recover = v16.inspect(good_3)
            require_eq(
                f"good_3 stock_fallbacks ({before_recover})",
                before_recover["stock_fallbacks"],
                5,
            )
            v16.debug.set_compile_fuel(None)
            require_eq("compile(good_3) recovered", v16._v16.compile(good_3), True)
            require_eq("call(good_3, 6) recovered", v16._v16.call(good_3, 6), 45)
            for idx in range(4):
                require_eq(f"good_3(6) recovered iter={idx}", good_3(6), 45)
            after_recover = v16.inspect(good_3)

            v16.debug.set_max_code_bytes(0)
            def budget_gated(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 1
                return s
            for idx in range(4):
                require_eq(f"budget_gated(5) gated iter={idx}", budget_gated(5), 15)
            gated_before = v16.inspect(budget_gated)
            v16.debug.set_max_code_bytes(None)
            for idx in range(4):
                require_eq(f"budget_gated(5) open iter={idx}", budget_gated(5), 15)
            gated_after = v16.inspect(budget_gated)

            print(json.dumps({
                "good_1": v16.inspect(good_1),
                "good_2": v16.inspect(good_2),
                "before_recover": before_recover,
                "after_recover": after_recover,
                "gated_before": gated_before,
                "gated_after": gated_after,
            }))
            """
        )
        with tempfile.TemporaryDirectory(prefix="v16_fuel_bijection_") as tmpdir:
            trace_path = pathlib.Path(tmpdir) / "trace.jsonl"
            env = _clean_env()
            env["V16"] = "0"
            env["V16_MAX_COMPILES"] = "2"
            env["V16_TRACE_COMPILES"] = str(trace_path)
            cp = subprocess.run(
                [sys.executable, "-c", probe_script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            self.assertEqual(cp.returncode, 0, cp.stderr)
            traced = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        data = json.loads(cp.stdout)
        assert_native_witness(self, data["good_1"], min_calls=1, label="fuel good_1")
        assert_native_witness(self, data["good_2"], min_calls=1, label="fuel good_2")
        self.assertIs(data["before_recover"]["compiled"], False, data["before_recover"])
        self.assertIs(data["after_recover"]["compiled"], True, data["after_recover"])
        assert_counter_deltas(
            self,
            data["before_recover"],
            data["after_recover"],
            native_ok_returns=5,
            deopt_exits=0,
            stock_fallbacks=0,
            label="fuel recovered",
        )
        self.assertIs(data["gated_before"]["compiled"], False, data["gated_before"])
        self.assertIs(data["gated_after"]["compiled"], True, data["gated_after"])
        assert_counter_deltas(
            self,
            data["gated_before"],
            data["gated_after"],
            native_ok_returns=4,
            deopt_exits=0,
            stock_fallbacks=0,
            label="max_bytes recovered",
        )
        # 2 initial fuel + 2 recovered compiles == 4 traced units in exact 1..=4 ordinal order.
        self.assertEqual(
            [(row["seq"], row["qualname"]) for row in traced],
            [(1, "good_1"), (2, "good_2"), (3, "good_3"), (4, "budget_gated")],
            traced,
        )

    def test_code_bytes_block_with_finite_fuel(self) -> None:
        probe_script = _PROBE_HELPERS + textwrap.dedent(
            """\
            import json
            import os
            import v16
            import v16.debug

            v16.enable(warmup=1)
            v16.debug.set_max_code_bytes(0)

            def gated(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 1
                return s

            def second(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 2
                return s

            def third(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 3
                return s

            # Finite fuel (1) + max_code_bytes(0): repeated warm calls stay blocked on CodeBytes
            # and refund the ticket cleanly so raising max_code_bytes compiles `gated` as seq #1.
            for idx in range(8):
                require_eq(f"gated(5) blocked iter={idx}", gated(5), 15)
            require_eq("compile(gated) blocked", v16._v16.compile(gated), False)
            gated_blocked = v16.inspect(gated)
            stats_blocked = v16.stats()
            mem_blocked = v16.debug.memory_report()

            v16.debug.set_max_code_bytes(None)
            for idx in range(4):
                require_eq(f"gated(5) open iter={idx}", gated(5), 15)
            gated_open = v16.inspect(gated)

            # Remaining fuel is now 0 (explicitly set for unlimited-fuel run): `second` blocks on Fuel.
            if "V16_MAX_COMPILES" not in os.environ:
                v16.debug.set_compile_fuel(0)
            for idx in range(4):
                require_eq(f"second(5) no_fuel iter={idx}", second(5), 20)
            v16.debug.set_max_code_bytes(1024 * 1024)
            require_eq("compile(second) still no_fuel", v16._v16.compile(second), False)
            second_blocked = v16.inspect(second)

            # Raising fuel to a finite N=1 recovers `second` as seq #2 while leaving `third` blocked.
            v16.debug.set_compile_fuel(1)
            for idx in range(4):
                require_eq(f"second(5) refueled iter={idx}", second(5), 20)
            second_open = v16.inspect(second)
            for idx in range(4):
                require_eq(f"third(5) no_fuel iter={idx}", third(5), 25)
            require_eq("compile(third) no_fuel", v16._v16.compile(third), False)
            third_blocked = v16.inspect(third)

            # Raising fuel to unlimited compiles `fresh_ok` as seq #3 with zero fallbacks or deopts.
            v16.debug.set_compile_fuel(None)
            def fresh_ok(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 4
                return s
            for idx in range(4):
                require_eq(f"fresh_ok(5) unlimited iter={idx}", fresh_ok(5), 30)
            fresh_ok_info = v16.inspect(fresh_ok)

            print(json.dumps({
                "gated_blocked": gated_blocked,
                "stats_blocked": stats_blocked,
                "mem_blocked": mem_blocked,
                "gated_open": gated_open,
                "second_blocked": second_blocked,
                "second_open": second_open,
                "third_blocked": third_blocked,
                "fresh_ok": fresh_ok_info,
            }))
            """
        )
        for fuel_env in ("1", None):
            with tempfile.TemporaryDirectory(prefix="v16_fuel_bytes_iso_") as tmpdir:
                trace_path = pathlib.Path(tmpdir) / "trace.jsonl"
                env = _clean_env()
                env["V16"] = "0"
                env["V16_DEBUG"] = "1"
                if fuel_env is not None:
                    env["V16_MAX_COMPILES"] = fuel_env
                else:
                    env.pop("V16_MAX_COMPILES", None)
                env["V16_TRACE_COMPILES"] = str(trace_path)
                cp = subprocess.run(
                    [sys.executable, "-c", probe_script],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30.0,
                )
                self.assertEqual(cp.returncode, 0, cp.stderr)
                traced = [
                    json.loads(line)
                    for line in trace_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]

            size_blocks = [
                ln for ln in cp.stderr.splitlines() if "[v16] budget-blocked code_bytes" in ln
            ]
            gated_compiles = [ln for ln in cp.stderr.splitlines() if " gated (" in ln]
            self.assertEqual(
                len(size_blocks),
                1,
                f"fuel={fuel_env!r}: expected 1 rejected build across 8 calls, stderr:\n{cp.stderr}",
            )
            self.assertEqual(
                len(gated_compiles),
                1,
                f"fuel={fuel_env!r}: expected 1 compiled build for gated, stderr:\n{cp.stderr}",
            )
            fuel_blocks = [
                ln for ln in cp.stderr.splitlines() if "[v16] budget-blocked fuel" in ln
            ]
            self.assertGreaterEqual(
                len(fuel_blocks),
                1,
                f"fuel={fuel_env!r}: expected fuel rejection message on working stderr:\n{cp.stderr}",
            )

            data = json.loads(cp.stdout)
            self.assertIs(data["gated_blocked"]["compiled"], False, data["gated_blocked"])
            self.assertEqual(data["gated_blocked"]["stock_fallbacks"], 8, data["gated_blocked"])
            self.assertEqual(data["stats_blocked"]["compiled_functions"], 0, data["stats_blocked"])
            self.assertEqual(data["mem_blocked"]["active_units"], 0, data["mem_blocked"])
            self.assertEqual(data["mem_blocked"]["reclaimed_units"], 0, data["mem_blocked"])
            self.assertIs(data["gated_open"]["compiled"], True, data["gated_open"])
            assert_counter_deltas(
                self,
                data["gated_blocked"],
                data["gated_open"],
                native_ok_returns=4,
                deopt_exits=0,
                stock_fallbacks=0,
                label=f"gated open fuel={fuel_env}",
            )
            self.assertIs(data["second_blocked"]["compiled"], False, data["second_blocked"])
            self.assertEqual(data["second_blocked"]["stock_fallbacks"], 4, data["second_blocked"])
            self.assertIs(data["second_open"]["compiled"], True, data["second_open"])
            assert_counter_deltas(
                self,
                data["second_blocked"],
                data["second_open"],
                native_ok_returns=4,
                deopt_exits=0,
                stock_fallbacks=0,
                label=f"second refueled fuel={fuel_env}",
            )
            self.assertIs(data["third_blocked"]["compiled"], False, data["third_blocked"])
            self.assertEqual(data["third_blocked"]["stock_fallbacks"], 4, data["third_blocked"])
            assert_native_witness(
                self, data["fresh_ok"], min_calls=4, label=f"fresh_ok fuel={fuel_env}"
            )
            self.assertEqual(
                [(row["seq"], row["qualname"]) for row in traced],
                [(1, "gated"), (2, "second"), (3, "fresh_ok")],
                traced,
            )

    def test_per_sig_size_and_fallback_counts(self) -> None:
        probe_script = _PROBE_HELPERS + textwrap.dedent(
            """\
            import json
            import platform
            import v16
            import v16.debug

            v16.enable(warmup=1)

            def product(a, b):
                return a * b * b * b

            machine = platform.machine().lower()
            host_arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
            f_size = v16.debug.dry_run(product, (1.5, 2.5), arch=host_arch)["code_bytes"]
            i_size = v16.debug.dry_run(product, (2, 3), arch=host_arch)["code_bytes"]
            if not (0 < f_size < i_size):
                raise RuntimeError(f"expected 0 < float_size < int_size, got {f_size} vs {i_size}")

            # Warm mixed signature first, then cap to float/float size and hit int/int before float/float.
            require_eq("product(1.5, 3) #1", product(1.5, 3), 40.5)
            require_eq("product(1.5, 3) #2", product(1.5, 3), 40.5)
            prod_warm = v16.inspect(product)

            v16.debug.set_max_code_bytes(f_size)
            for idx in range(4):
                require_eq(f"product(2, 3) oversized iter={idx}", product(2, 3), 54)
            prod_after_int = v16.inspect(product)
            for idx in range(4):
                require_eq(f"product(1.5, 2.5) fits iter={idx}", product(1.5, 2.5), 23.4375)
            prod_after_flt = v16.inspect(product)
            for idx in range(2):
                require_eq(f"product(1.5, 3) stays native iter={idx}", product(1.5, 3), 40.5)
            prod_final = v16.inspect(product)

            def fn_a(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 10
                return s

            def fn_b(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 11
                return s

            def fn_c(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 12
                return s

            def fn_d(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 13
                return s

            def strict_ok(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 14
                return s

            # Direction A: fuel=0 -> max_code_bytes=0 + fuel=1.
            v16.debug.set_max_code_bytes(None)
            v16.debug.set_compile_fuel(0)
            require_eq("fn_a(5) fuel=0", fn_a(5), 60)
            require_eq("fn_b(5) fuel=0", fn_b(5), 65)
            a0, b0 = v16.inspect(fn_a), v16.inspect(fn_b)
            v16.debug.set_max_code_bytes(0)
            v16.debug.set_compile_fuel(1)
            require_eq("compile(fn_a) size=0", v16._v16.compile(fn_a), False)
            require_eq("call(fn_b, 5) size=0", v16._v16.call(fn_b, 5), 65)
            a1, b1 = v16.inspect(fn_a), v16.inspect(fn_b)

            # Direction B: max_code_bytes=0 -> fuel=0 + max_code_bytes=None.
            require_eq("fn_c(5) size=0", fn_c(5), 70)
            require_eq("fn_d(5) size=0", fn_d(5), 75)
            c0, d0 = v16.inspect(fn_c), v16.inspect(fn_d)
            v16.debug.set_compile_fuel(0)
            v16.debug.set_max_code_bytes(None)
            require_eq("compile(fn_c) fuel=0", v16._v16.compile(fn_c), False)
            require_eq("call(fn_d, 5) fuel=0", v16._v16.call(fn_d, 5), 75)
            c1, d1 = v16.inspect(fn_c), v16.inspect(fn_d)

            # Non-budget lift failure after refueling: compile-only adds 0, explicit call adds 1.
            UNKNOWN_CALL = len
            def bad_compile_only(x: int) -> int:
                return UNKNOWN_CALL((x, x))
            def bad_explicit_call(x: int) -> int:
                return UNKNOWN_CALL((x, x))
            v16.debug.set_compile_fuel(0)
            v16.debug.set_max_code_bytes(None)
            require_eq("bad_compile_only(3) fuel=0", bad_compile_only(3), 2)
            require_eq("bad_explicit_call(3) fuel=0", bad_explicit_call(3), 2)
            bc0, be0 = v16.inspect(bad_compile_only), v16.inspect(bad_explicit_call)
            v16.debug.set_compile_fuel(1)
            require_eq("compile(bad_compile_only)", v16._v16.compile(bad_compile_only), False)
            require_eq("call(bad_explicit_call, 3)", v16._v16.call(bad_explicit_call, 3), 2)
            bc1, be1 = v16.inspect(bad_compile_only), v16.inspect(bad_explicit_call)

            # Recovery adds zero fallbacks and runs natively.
            v16.debug.set_compile_fuel(None)
            require_eq("fn_a(5) rec #1", fn_a(5), 60)
            require_eq("fn_a(5) rec #2", fn_a(5), 60)
            a_rec = v16.inspect(fn_a)
            require_eq("strict_ok(5) #1", strict_ok(5), 80)
            require_eq("strict_ok(5) #2", strict_ok(5), 80)

            print(json.dumps({
                "prod_warm": prod_warm, "prod_after_int": prod_after_int,
                "prod_after_flt": prod_after_flt, "prod_final": prod_final,
                "a0": a0, "a1": a1, "b0": b0, "b1": b1,
                "c0": c0, "c1": c1, "d0": d0, "d1": d1,
                "bc0": bc0, "bc1": bc1, "be0": be0, "be1": be1,
                "a_rec": a_rec, "strict_ok": v16.inspect(strict_ok),
            }))
            """
        )
        env = _clean_env()
        env["V16"] = "0"
        env["V16_DEBUG"] = "1"
        cp = subprocess.run(
            [sys.executable, "-c", probe_script],
            env=env,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        self.assertEqual(cp.returncode, 0, cp.stderr)
        prod_blocks = [
            ln for ln in cp.stderr.splitlines() if "[v16] budget-blocked code_bytes arity=2" in ln
        ]
        self.assertEqual(len(prod_blocks), 1, cp.stderr)

        data = json.loads(cp.stdout)
        assert_native_witness(self, data["prod_warm"], min_calls=2, label="product mixed warm")
        assert_counter_deltas(
            self,
            data["prod_warm"],
            data["prod_after_int"],
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=4,
            label="product oversized int",
        )
        assert_counter_deltas(
            self,
            data["prod_after_int"],
            data["prod_after_flt"],
            native_ok_returns=4,
            deopt_exits=0,
            stock_fallbacks=0,
            label="product smaller float",
        )
        assert_counter_deltas(
            self,
            data["prod_after_flt"],
            data["prod_final"],
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=0,
            label="product original mixed",
        )
        sigs = [e["param_types"] for e in data["prod_final"]["entries"]]
        self.assertIn(["f64", "i64"], sigs, data["prod_final"])
        self.assertIn(["f64", "f64"], sigs, data["prod_final"])
        self.assertNotIn(["i64", "i64"], sigs, data["prod_final"])

        for tag, before, after, exp_fb in (
            ("dirA compile", "a0", "a1", 0),
            ("dirA call", "b0", "b1", 1),
            ("dirB compile", "c0", "c1", 0),
            ("dirB call", "d0", "d1", 1),
            ("lift compile", "bc0", "bc1", 0),
            ("lift call", "be0", "be1", 1),
        ):
            assert_counter_deltas(
                self,
                data[before],
                data[after],
                native_ok_returns=0,
                deopt_exits=0,
                stock_fallbacks=exp_fb,
                label=tag,
            )
        assert_counter_deltas(
            self,
            data["a1"],
            data["a_rec"],
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=0,
            label="dirA recovered native",
        )
        assert_native_witness(self, data["strict_ok"], min_calls=2, label="strict_ok")

    def test_debug_broken_stderr_no_panic(self) -> None:
        probe_script = textwrap.dedent(
            """\
            import json
            import sys
            import v16
            import v16.debug

            # Wait until parent closes the stderr pipe read end so writes trigger EPIPE.
            sys.stdin.readline()
            v16.enable(warmup=1)

            def fuel_fn(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 1
                return s

            def size_fn(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 2
                return s

            def obs(val):
                return {"val": val, "type": type(val).__name__}

            f_blk_r = obs(fuel_fn(5))
            f_blk_i = v16.inspect(fuel_fn)
            v16.debug.set_compile_fuel(1)
            f_rec_r = obs(fuel_fn(5))
            f_rec_i = v16.inspect(fuel_fn)

            v16.debug.set_compile_fuel(None)
            v16.debug.set_max_code_bytes(0)
            s_blk_r = obs(size_fn(5))
            s_blk_i = v16.inspect(size_fn)
            v16.debug.set_max_code_bytes(None)
            s_rec_r = obs(size_fn(5))
            s_rec_i = v16.inspect(size_fn)

            print(json.dumps({
                "f_blk_r": f_blk_r, "f_blk_i": f_blk_i,
                "f_rec_r": f_rec_r, "f_rec_i": f_rec_i,
                "s_blk_r": s_blk_r, "s_blk_i": s_blk_i,
                "s_rec_r": s_rec_r, "s_rec_i": s_rec_i,
            }))
            """
        )
        with tempfile.TemporaryDirectory(prefix="v16_broken_stderr_") as tmpdir:
            trace_path = pathlib.Path(tmpdir) / "trace.jsonl"
            env = _clean_env()
            env["V16"] = "0"
            env["V16_DEBUG"] = "1"
            env["V16_MAX_COMPILES"] = "0"
            env["V16_TRACE_COMPILES"] = str(trace_path)
            proc = subprocess.Popen(
                [sys.executable, "-c", probe_script],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert proc.stderr is not None and proc.stdin is not None
            proc.stderr.close()
            out, _ = proc.communicate("go\n", timeout=30.0)
            self.assertEqual(proc.returncode, 0, f"broken stderr crashed child, stdout={out!r}")
            traced = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        data = json.loads(out)
        for call_lbl, key, expected in (
            ("fuel_fn(5) blocked", "f_blk_r", {"val": 15, "type": "int"}),
            ("fuel_fn(5) recovered", "f_rec_r", {"val": 15, "type": "int"}),
            ("size_fn(5) blocked", "s_blk_r", {"val": 20, "type": "int"}),
            ("size_fn(5) recovered", "s_rec_r", {"val": 20, "type": "int"}),
        ):
            self.assertEqual(
                data[key],
                expected,
                f"{call_lbl}: actual={data[key]!r} != expected={expected!r}",
            )
        self.assertEqual(data["f_blk_i"]["stock_fallbacks"], 1, data["f_blk_i"])
        self.assertEqual(data["s_blk_i"]["stock_fallbacks"], 1, data["s_blk_i"])
        assert_counter_deltas(
            self,
            data["f_blk_i"],
            data["f_rec_i"],
            native_ok_returns=1,
            deopt_exits=0,
            stock_fallbacks=0,
            label="fuel_fn recovered with broken stderr",
        )
        assert_counter_deltas(
            self,
            data["s_blk_i"],
            data["s_rec_i"],
            native_ok_returns=1,
            deopt_exits=0,
            stock_fallbacks=0,
            label="size_fn recovered with broken stderr",
        )
        self.assertEqual(
            [(row["seq"], row["qualname"]) for row in traced],
            [(1, "fuel_fn"), (2, "size_fn")],
            traced,
        )

    def test_global_rebind_expires_size_block(self) -> None:
        probe_script = _PROBE_HELPERS + textwrap.dedent(
            """\
            import json
            import platform
            import v16
            import v16.debug

            v16.enable(warmup=1)
            ns = {"OP": abs, "UNRELATED": 1}
            exec("def rebound_op(x):\\n    return OP(x)\\n", ns)
            rebound_op = ns["rebound_op"]

            machine = platform.machine().lower()
            host_arch = "arm64" if machine in ("arm64", "aarch64") else "x86_64"
            abs_i = v16.debug.dry_run(rebound_op, (3,), arch=host_arch)["code_bytes"]
            ns["OP"] = int
            int_i = v16.debug.dry_run(rebound_op, (3,), arch=host_arch)["code_bytes"]
            if not (0 < int_i < abs_i):
                raise RuntimeError(f"expected 0 < int_i < abs_i, got {int_i} vs {abs_i}")

            ns["OP"] = abs
            require_eq("rebound_op(-2.5) #1", rebound_op(-2.5), 2.5)
            require_eq("rebound_op(-2.5) #2", rebound_op(-2.5), 2.5)
            warm_flt = v16.inspect(rebound_op)

            v16.debug.set_max_code_bytes(int_i)
            for idx in range(4):
                require_eq(f"rebound_op(-7) abs iter={idx}", rebound_op(-7), 7)
            ns["UNRELATED"] = 999
            for idx in range(2):
                require_eq(f"rebound_op(-7) unrelated iter={idx}", rebound_op(-7), 7)
            after_abs = v16.inspect(rebound_op)

            # Rebind OP to smaller `int` without touching max_code_bytes (first call retires stale float spec).
            ns["OP"] = int
            for idx in range(3):
                require_eq(f"rebound_op(-7) int iter={idx}", rebound_op(-7), -7)
            after_int = v16.inspect(rebound_op)

            print(json.dumps({
                "warm_flt": warm_flt,
                "after_abs": after_abs,
                "after_int": after_int,
            }))
            """
        )
        env = _clean_env()
        env["V16"] = "0"
        env["V16_DEBUG"] = "1"
        cp = subprocess.run(
            [sys.executable, "-c", probe_script],
            env=env,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        self.assertEqual(cp.returncode, 0, cp.stderr)
        size_blocks = [
            ln for ln in cp.stderr.splitlines() if "[v16] budget-blocked code_bytes arity=1" in ln
        ]
        self.assertEqual(len(size_blocks), 1, cp.stderr)
        data = json.loads(cp.stdout)
        assert_native_witness(self, data["warm_flt"], min_calls=2, label="rebound_op warm float")
        assert_counter_deltas(
            self,
            data["warm_flt"],
            data["after_abs"],
            native_ok_returns=0,
            deopt_exits=0,
            stock_fallbacks=6,
            label="rebound_op abs blocked",
        )
        assert_counter_deltas(
            self,
            data["after_abs"],
            data["after_int"],
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=1,
            label="rebound_op int recovered",
        )
        sigs = [e["param_types"] for e in data["after_int"]["entries"]]
        self.assertIn(["i64"], sigs, data["after_int"])

    def test_monitored_explicit_call_fallback(self) -> None:
        probe_script = _PROBE_HELPERS + textwrap.dedent(
            """\
            import json
            import sys
            import v16
            import v16.debug

            v16.enable(warmup=1)
            UNKNOWN_CALL = len
            seen_calls = []

            def m_budget(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 1
                return s

            def m_lift(x: int) -> int:
                return UNKNOWN_CALL((x, x))

            def mon_ok(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 2
                return s

            tool_id = 2
            sys.monitoring.use_tool_id(tool_id, "v16_test_mon")
            try:
                sys.monitoring.register_callback(
                    tool_id,
                    sys.monitoring.events.CALL,
                    lambda code, off, callable_obj, arg0: seen_calls.append(getattr(callable_obj, "__name__", "")),
                )
                sys.monitoring.set_events(tool_id, sys.monitoring.events.CALL)

                v16.debug.set_compile_fuel(0)
                require_eq("compile(m_budget) mon", v16._v16.compile(m_budget), False)
                mb0 = v16.inspect(m_budget)
                require_eq("call(m_budget, 5) mon", v16._v16.call(m_budget, 5), 15)
                mb1 = v16.inspect(m_budget)

                v16.debug.set_compile_fuel(1)
                require_eq("compile(m_lift) mon", v16._v16.compile(m_lift), False)
                ml0 = v16.inspect(m_lift)
                require_eq("call(m_lift, 3) mon", v16._v16.call(m_lift, 3), 2)
                ml1 = v16.inspect(m_lift)
            finally:
                sys.monitoring.set_events(tool_id, 0)
                sys.monitoring.free_tool_id(tool_id)

            v16.debug.set_compile_fuel(None)
            require_eq("m_budget(5) rec #1", m_budget(5), 15)
            require_eq("m_budget(5) rec #2", m_budget(5), 15)
            mb_rec = v16.inspect(m_budget)
            require_eq("mon_ok(5) #1", mon_ok(5), 20)
            require_eq("mon_ok(5) #2", mon_ok(5), 20)

            print(json.dumps({
                "mb0": mb0, "mb1": mb1, "ml0": ml0, "ml1": ml1,
                "mb_rec": mb_rec, "mon_ok": v16.inspect(mon_ok),
                "seen_calls": seen_calls,
            }))
            """
        )
        env = _clean_env()
        env["V16"] = "0"
        cp = subprocess.run(
            [sys.executable, "-c", probe_script],
            env=env,
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        self.assertEqual(cp.returncode, 0, cp.stderr)
        data = json.loads(cp.stdout)
        self.assertEqual(data["mb0"]["stock_fallbacks"], 0, data["mb0"])
        self.assertEqual(data["mb1"]["stock_fallbacks"], 1, data["mb1"])
        self.assertEqual(data["ml0"]["stock_fallbacks"], 0, data["ml0"])
        self.assertEqual(data["ml1"]["stock_fallbacks"], 1, data["ml1"])
        self.assertGreater(len(data["seen_calls"]), 0, data)
        assert_counter_deltas(
            self,
            data["mb1"],
            data["mb_rec"],
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=0,
            label="m_budget unmonitored recovery",
        )
        assert_native_witness(self, data["mon_ok"], min_calls=2, label="mon_ok")

    def test_trace_seq_monotonic_after_reset(self) -> None:
        probe_script = _PROBE_HELPERS + textwrap.dedent(
            """\
            import json
            import v16
            import v16.debug

            v16.enable(warmup=1)

            def fn_a(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 1
                return s

            def fn_b(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 2
                return s

            def fn_c(n: int) -> int:
                s = 0
                for i in range(n):
                    s += i + 3
                return s

            require_eq("fn_a(5) #1", fn_a(5), 15)
            require_eq("fn_a(5) #2", fn_a(5), 15)

            v16.debug.set_max_code_bytes(0)
            require_eq("fn_b(5) blocked #1", fn_b(5), 20)
            require_eq("fn_b(5) blocked #2", fn_b(5), 20)
            b_blk = v16.inspect(fn_b)

            st_reset = v16.stats(reset=True)
            v16.debug.set_max_code_bytes(None)
            require_eq("fn_b(5) recovered #1", fn_b(5), 20)
            require_eq("fn_b(5) recovered #2", fn_b(5), 20)
            b_rec = v16.inspect(fn_b)
            st_after = v16.stats()

            require_eq("fn_c(5) exhausted #1", fn_c(5), 25)
            require_eq("fn_c(5) exhausted #2", fn_c(5), 25)

            print(json.dumps({
                "fn_a": v16.inspect(fn_a),
                "b_blk": b_blk,
                "b_rec": b_rec,
                "fn_c": v16.inspect(fn_c),
                "st_reset": st_reset,
                "st_after": st_after,
            }))
            """
        )
        with tempfile.TemporaryDirectory(prefix="v16_trace_seq_") as tmpdir:
            trace_path = pathlib.Path(tmpdir) / "trace.jsonl"
            env = _clean_env()
            env["V16"] = "0"
            env["V16_MAX_COMPILES"] = "2"
            env["V16_TRACE_COMPILES"] = str(trace_path)
            cp = subprocess.run(
                [sys.executable, "-c", probe_script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            self.assertEqual(cp.returncode, 0, cp.stderr)
            traced = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        data = json.loads(cp.stdout)
        assert_native_witness(self, data["fn_a"], min_calls=2, label="trace fn_a")
        self.assertEqual(data["st_reset"]["compiled_functions"], 1, data["st_reset"])
        self.assertEqual(data["st_after"]["compiled_functions"], 1, data["st_after"])
        assert_counter_deltas(
            self,
            data["b_blk"],
            data["b_rec"],
            native_ok_returns=2,
            deopt_exits=0,
            stock_fallbacks=0,
            label="trace fn_b recovered",
        )
        self.assertIs(data["fn_c"]["compiled"], False, data["fn_c"])
        self.assertEqual(data["fn_c"]["stock_fallbacks"], 2, data["fn_c"])
        self.assertEqual(
            [(row["seq"], row["qualname"]) for row in traced],
            [(1, "fn_a"), (2, "fn_b")],
            traced,
        )

    def test_probe_require_eq_diagnostics(self) -> None:
        script = _PROBE_HELPERS + "\nrequire_eq('probe_x(7)', 99, 42)\n"
        for flags in ([], ["-O"]):
            cp = subprocess.run(
                [sys.executable, *flags, "-c", script],
                env=_clean_env(),
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            self.assertNotEqual(cp.returncode, 0, f"flags={flags} unexpectedly succeeded")
            for token in ("probe_x(7)", "actual=99", "expected=42"):
                self.assertIn(token, cp.stderr, f"flags={flags} missing {token!r}: {cp.stderr}")

    def test_bisect_nvme_tmpdir(self) -> None:
        """bisect_command avoids /tmp, /private/tmp, symlinks to them, and read-only TMPDIR."""
        from unittest import mock
        import v16

        sys_roots = ("/tmp", "/private/tmp")
        is_sys_tmp = lambda p: any(
            os.path.realpath(p) == r or os.path.realpath(p).startswith(r + os.sep) for r in sys_roots
        )
        orig_tmp = v16.debug.tempfile.TemporaryDirectory
        with v16.debug._scratch_tmpdir(prefix="v16_cli_ro_") as base:
            link_tmp = os.path.join(base, "link_tmp")
            cache_dir = os.path.join(base, "cache")
            os.makedirs(cache_dir)
            os.symlink("/tmp", link_tmp)
            seen: list[tuple[object, str]] = []

            def spy_tmp(*args, **kwargs):
                raw_dir = kwargs["dir"] if "dir" in kwargs else (args[2] if len(args) > 2 else None)
                td = orig_tmp(*args, **kwargs)
                seen.append((raw_dir, td.name))
                return td

            with (
                mock.patch.dict(os.environ, {"TMPDIR": link_tmp, "XDG_CACHE_HOME": cache_dir}, clear=False),
                mock.patch.object(v16.debug.tempfile, "TemporaryDirectory", side_effect=spy_tmp),
            ):
                res = v16.debug.bisect_command([sys.executable, "-c", "print('ok')"], warmup=2, timeout_sec=15.0)
            self.assertEqual(res["status"], "clean", res)
            self.assertTrue(
                seen and all(isinstance(r, str) and r and not is_sys_tmp(r) and not is_sys_tmp(a) for r, a in seen),
                seen,
            )


if __name__ == "__main__":
    unittest.main()
