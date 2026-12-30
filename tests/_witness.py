# SPDX-License-Identifier: MIT
"""Canonical strict native-execution witness and counter-delta assertions for V16 tests."""

from __future__ import annotations

import unittest
from collections.abc import Mapping
from typing import Any


def assert_native_witness(
    test_case: unittest.TestCase,
    info: Mapping[str, Any],
    *,
    min_calls: int = 1,
    label: str = "",
) -> None:
    """Verify full per-function native execution with zero fallbacks and zero deopts."""
    if min_calls < 1:
        raise ValueError(f"min_calls must be >= 1, got {min_calls}")
    prefix = f"{label}: " if label else ""
    test_case.assertIs(info.get("compiled"), True, f"{prefix}not compiled: {info}")
    native_ok = int(info.get("native_ok_returns", 0))
    test_case.assertGreaterEqual(
        native_ok,
        min_calls,
        f"{prefix}native_ok_returns={native_ok} < min_calls={min_calls}: {info}",
    )
    test_case.assertEqual(
        info.get("stock_fallbacks", -1),
        0,
        f"{prefix}unexpected stock_fallbacks={info.get('stock_fallbacks')}: {info}",
    )
    test_case.assertEqual(
        info.get("deopt_exits", -1),
        0,
        f"{prefix}unexpected deopt_exits={info.get('deopt_exits')}: {info}",
    )


def assert_counter_deltas(
    test_case: unittest.TestCase,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    native_ok_returns: int | None = None,
    stock_fallbacks: int | None = None,
    deopt_exits: int | None = None,
    label: str = "",
    **extra: int,
) -> None:
    """Assert exact integer counter deltas between two `inspect()` / `stats()` snapshots."""
    expected: dict[str, int] = {}
    if native_ok_returns is not None:
        expected["native_ok_returns"] = native_ok_returns
    if stock_fallbacks is not None:
        expected["stock_fallbacks"] = stock_fallbacks
    if deopt_exits is not None:
        expected["deopt_exits"] = deopt_exits
    expected.update(extra)
    if not expected:
        raise ValueError("assert_counter_deltas requires at least one counter delta")
    prefix = f"{label}: " if label else ""
    for key, delta in expected.items():
        if key not in before or key not in after:
            test_case.fail(f"{prefix}missing counter key {key!r} (before={before}, after={after})")
        actual = int(after[key]) - int(before[key])
        test_case.assertEqual(
            actual,
            delta,
            f"{prefix}{key} delta {actual} != expected {delta} "
            f"(before={before[key]}, after={after[key]})",
        )
