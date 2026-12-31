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

from _witness import assert_native_witness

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

    def test_cli_inspect_cached_closure(self) -> None:
        if not getattr(sys, "_is_gil_enabled", lambda: True)():
            return
        snippet = textwrap.dedent(
            """\
            import gc

            def make_adder(val):
                def add(x):
                    return x + val
                return add

            first = make_adder(10)
            for _ in range(16):
                assert first(3) == 13
            del first
            gc.collect()

            retained = [make_adder(20)]
            for _ in range(16):
                assert retained[0](3) == 23

            renamed = [make_adder(30)]
            renamed[0].__qualname__ = "custom_cached_adder"
            for _ in range(16):
                assert renamed[0](3) == 33
            print("CACHE_CLI_OK")
            """
        )
        cp = _run_v16(
            "--inspect=make_adder.<locals>.add,custom_cached_adder",
            "--json",
            "-c",
            snippet,
        )
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual(cp.stdout, "CACHE_CLI_OK\n")
        payload = json.loads(cp.stderr)
        self.assertEqual(payload["missing"], [], payload)
        by_name = {entry["qualname"]: entry for entry in payload["inspect"]}
        self.assertIn("make_adder.<locals>.add", by_name, payload)
        self.assertIn("custom_cached_adder", by_name, payload)
        assert_native_witness(
            self, by_name["make_adder.<locals>.add"], min_calls=1, label="cached_default_name"
        )
        assert_native_witness(
            self, by_name["custom_cached_adder"], min_calls=1, label="cached_custom_name"
        )
        for unit in payload.get("compiled_units", []):
            self.assertNotEqual(unit.get("qualname"), "<fn>", payload)


if __name__ == "__main__":
    unittest.main()
