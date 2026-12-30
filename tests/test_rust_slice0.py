# SPDX-License-Identifier: MIT
"""Live CPython 3.15 integration tests for the Rust Slice-0 `_v16_rs` walking skeleton."""

from __future__ import annotations

import pathlib
import random
import sys
import unittest

import _v16_rs


def _add(a, b):
    return a + b


def _sub(a, b):
    return a - b


def _mul(a, b):
    return a * b


def _poly(a, b, c):
    return (a + b) * (a - c) + 7


def _is_nop_line(line: str) -> bool:
    head = line.strip().split(None, 1)[0].lower() if line.strip() else ""
    return head in ("nop", "fnop")


def assert_native_witness(tc: unittest.TestCase, info: dict[str, object], label: str = "") -> None:
    prefix = f"{label}: " if label else ""
    tc.assertIs(info["compiled"], True, f"{prefix}not compiled")
    tc.assertGreater(int(info["native_ok_returns"]), 0, f"{prefix}native_ok_returns == 0")  # type: ignore[arg-type]
    tc.assertEqual(info["stock_fallbacks"], 0, f"{prefix}unexpected stock_fallbacks={info['stock_fallbacks']}")
    tc.assertEqual(info["deopt_exits"], 0, f"{prefix}unexpected deopt_exits={info['deopt_exits']}")


class TestRustSlice0(unittest.TestCase):
    def test_scalar_arithmetic_native_execution(self) -> None:
        self.assertTrue(_v16_rs.compile(_add))
        self.assertTrue(_v16_rs.compile(_sub))
        self.assertTrue(_v16_rs.compile(_mul))
        self.assertTrue(_v16_rs.compile(_poly))

        self.assertEqual(_v16_rs.call(_add, 19, 23), 42)
        self.assertEqual(_v16_rs.call(_sub, 100, 58), 42)
        self.assertEqual(_v16_rs.call(_mul, 6, 7), 42)
        self.assertEqual(_v16_rs.call(_poly, 10, 5, 3), (10 + 5) * (10 - 3) + 7)

        for fn in (_add, _sub, _mul, _poly):
            info = _v16_rs.inspect(fn)
            assert_native_witness(self, info, fn.__name__)
            self.assertTrue(info["prim_ir"], f"{fn.__name__} missing prim_ir")
            self.assertIn("Return", info["supported_ops"])

    def test_overflow_deopts_to_exact_python_bigint(self) -> None:
        def ovf_add(a, b):
            return a + b

        res = _v16_rs.call(ovf_add, 2**62, 2**62)
        self.assertEqual(res, 2**63)
        self.assertIs(type(res), int)
        info = _v16_rs.inspect(ovf_add)
        self.assertTrue(info["compiled"])
        self.assertGreaterEqual(info["deopt_exits"], 1)

    def test_bool_float_fallback_and_refcount_invariance(self) -> None:
        def fb_add(a, b):
            return a + b

        # Ensure compiled first before exercising non-i64/bool fallback paths.
        self.assertTrue(_v16_rs.compile(fb_add))
        x = 1234567890
        y = 987654321
        fval = 3.5
        _ = _v16_rs.call(fb_add, x, y)
        rx0, ry0 = sys.getrefcount(x), sys.getrefcount(y)
        for _ in range(50):
            self.assertEqual(_v16_rs.call(fb_add, x, y), x + y)
        self.assertEqual(sys.getrefcount(x) - rx0, 0)
        self.assertEqual(sys.getrefcount(y) - ry0, 0)

        r_bool = _v16_rs.call(fb_add, True, False)
        self.assertEqual(r_bool, 1)
        self.assertIs(type(r_bool), int)

        rf0 = sys.getrefcount(fval)
        r_flt = _v16_rs.call(fb_add, fval, 1.5)
        self.assertEqual(r_flt, 5.0)
        self.assertIs(type(r_flt), float)
        self.assertEqual(sys.getrefcount(fval) - rf0, 0)

        info = _v16_rs.inspect(fb_add)
        self.assertGreaterEqual(info["stock_fallbacks"], 2)

    def test_dual_isa_dry_run_zero_nops(self) -> None:
        for arch in ("x86_64", "arm64"):
            res = _v16_rs.dry_run(_poly, arch)
            self.assertGreater(res["bytes_len"], 0)
            asm = res["asm"]
            self.assertTrue(asm, f"empty asm for {arch}")
            self.assertFalse(any(_is_nop_line(line) for line in asm), f"NOP found in {arch}: {asm}")

    def test_abi_layout_ffi_panic_and_zero_rwx(self) -> None:
        layout = _v16_rs.abi_layout()
        self.assertGreater(layout["pyobject_size"], 0)
        self.assertGreater(layout["pycode_size"], 0)
        self.assertEqual(layout["codeunit_size"], 2)

        with self.assertRaises(RuntimeError):
            _v16_rs.trigger_ffi_panic()

        if sys.platform.startswith("linux"):
            maps = pathlib.Path("/proc/self/maps").read_text(encoding="utf-8")
            rwx = [
                line for line in maps.splitlines()
                if len(line.split()) >= 2 and "w" in line.split()[1] and "x" in line.split()[1]
            ]
            self.assertEqual(rwx, [], f"found RWX mappings: {rwx}")

    def test_random_arithmetic_fuzz_50_cases(self) -> None:
        rng = random.Random(202700)
        compiled_count = 0
        vars_3 = ("a", "b", "c")
        ops = ("+", "-", "*")
        for idx in range(50):
            expr = rng.choice(vars_3)
            for _ in range(rng.randint(1, 5)):
                rhs = rng.choice((*vars_3, str(rng.randint(0, 200))))
                expr = f"({expr} {rng.choice(ops)} {rhs})"
            ns: dict[str, object] = {}
            exec(f"def f_{idx}(a, b, c):\n    return {expr}\n", ns)
            fn = ns[f"f_{idx}"]
            if _v16_rs.compile(fn):
                compiled_count += 1
            for _ in range(3):
                args = (rng.randint(-5000, 5000), rng.randint(-5000, 5000), rng.randint(-5000, 5000))
                self.assertEqual(_v16_rs.call(fn, *args), fn(*args), f"mismatch on {expr} {args}")
        self.assertGreaterEqual(compiled_count, 40, f"expected >=80% compiled, got {compiled_count}/50")


if __name__ == "__main__":
    unittest.main()
