# SPDX-License-Identifier: MIT
"""Packaging and import verification for the maturin-built `v16` wheel/package."""

from __future__ import annotations

import importlib
import pathlib
import unittest

import v16
import v16.cli
from v16 import _v16


class TestPackaging(unittest.TestCase):
    def tearDown(self) -> None:
        v16.disable()

    def test_import_version_and_extension_colocated(self) -> None:
        self.assertEqual(v16.__version__, "0.1.0")
        self.assertIs(importlib.import_module("v16._v16"), _v16)
        self.assertTrue(callable(v16.cli.main))

        pkg_file = getattr(v16, "__file__", None)
        ext_file = getattr(_v16, "__file__", None)
        self.assertIsNotNone(pkg_file, "v16.__file__ missing")
        self.assertIsNotNone(ext_file, "v16._v16.__file__ missing")
        assert pkg_file is not None and ext_file is not None

        pkg_path = pathlib.Path(pkg_file).resolve()
        ext_path = pathlib.Path(ext_file).resolve()
        self.assertTrue(pkg_path.is_file(), f"missing package file: {pkg_path}")
        self.assertTrue(ext_path.is_file(), f"missing extension binary: {ext_path}")
        self.assertEqual(
            ext_path.parent,
            pkg_path.parent,
            f"v16._v16 ({ext_path}) not loaded from v16 package directory ({pkg_path.parent})",
        )
        self.assertTrue(
            ext_path.name.startswith("_v16."),
            f"unexpected extension filename: {ext_path.name}",
        )

    def test_native_compile_and_three_invariant_witness(self) -> None:
        v16.enable(warmup=1)

        def sum_scaled(n: int, scale: int) -> int:
            acc = 0
            for i in range(n):
                acc += i * scale
            return acc

        with v16.disabled():
            expected = sum_scaled(32, 3)

        got = 0
        for _ in range(4):
            got = sum_scaled(32, 3)
        self.assertEqual(got, expected)

        info = v16.inspect(sum_scaled)
        self.assertIs(info["compiled"], True, f"not compiled: {info}")
        self.assertGreater(info["native_ok_returns"], 0, f"zero native returns: {info}")
        self.assertEqual(info["stock_fallbacks"], 0, f"unexpected stock_fallbacks: {info}")
        self.assertEqual(info["deopt_exits"], 0, f"unexpected deopt_exits: {info}")


if __name__ == "__main__":
    unittest.main()
