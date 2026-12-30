# SPDX-License-Identifier: MIT
"""Free-threaded (CPython 3.15t) concurrency & watcher-race stress suite."""

from __future__ import annotations

import gc
import importlib
import importlib.util
import os
import threading
import unittest
from typing import Any


def _load_v16() -> Any:
    name = os.environ.get("V16_MODULE", "").strip()
    if name:
        return importlib.import_module(name)
    if importlib.util.find_spec("_v16_rs") is not None:
        return importlib.import_module("_v16_rs")
    return importlib.import_module("v16")


_V16 = _load_v16()


class TestFreeThreadedRaces(unittest.TestCase):
    def tearDown(self) -> None:
        _V16.disable()

    def test_runtime_free_threaded_flag_contract(self) -> None:
        if os.environ.get("V16_REQUIRE_FREE_THREADED") == "1":
            self.assertTrue(hasattr(_V16, "abi_layout"), "abi_layout required under 3.15t gate")
            layout = _V16.abi_layout()
            self.assertTrue(layout["is_free_threaded"], f"expected free-threaded build, got {layout}")
        elif hasattr(_V16, "abi_layout"):
            layout = _V16.abi_layout()
            self.assertIsInstance(layout["is_free_threaded"], bool)

    def test_8_thread_barrier_lifecycle_and_mutation_storm(self) -> None:
        _V16.enable(warmup=1)
        ns: dict[str, Any] = {"G": 3}
        exec(
            "def hot_fn(a, b=2):\n"
            "    acc = a + b + G\n"
            "    for i in range(6):\n"
            "        acc += i\n"
            "    return acc\n",
            ns,
        )
        hot_fn = ns["hot_fn"]
        # Prime before spawning threads.
        self.assertEqual(hot_fn(10), 10 + 2 + 3 + 15)

        n_threads = 8
        barrier = threading.Barrier(n_threads, timeout=15)
        errors: list[BaseException] = []
        err_lock = threading.Lock()
        done_counts = [0] * n_threads

        def record_err(exc: BaseException) -> None:
            with err_lock:
                errors.append(exc)

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                for step in range(80):
                    if tid == 0:
                        if step % 2 == 0:
                            _V16.disable()
                        else:
                            _V16.enable(warmup=1)
                    elif tid == 1:
                        ns["G"] = 3 if (step % 2 == 0) else 7
                    elif tid == 2:
                        hot_fn.__defaults__ = (2,) if (step % 2 == 0) else (5,)
                    elif tid == 3:
                        tmp_ns: dict[str, Any] = {}
                        exec(f"def eph_{step}(x):\n    return x * 2 + {step}\n", tmp_ns)
                        fn = tmp_ns[f"eph_{step}"]
                        res = fn(step)
                        if res != step * 2 + step:
                            raise AssertionError(f"ephem mismatch: {res} != {step * 3}")
                        del fn, tmp_ns
                    else:
                        out = hot_fn(step)
                        if out not in {
                            step + 2 + 3 + 15,
                            step + 2 + 7 + 15,
                            step + 5 + 3 + 15,
                            step + 5 + 7 + 15,
                        }:
                            raise AssertionError(f"hot_fn produced impossible value {out} for step={step}")
                    done_counts[tid] += 1
            except BaseException as exc:  # noqa: BLE001
                record_err(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
            self.assertFalse(t.is_alive(), "worker thread deadlocked")
        self.assertEqual(errors, [], f"race errors: {errors!r}")
        self.assertEqual(done_counts, [80] * n_threads)
        gc.collect()

    def test_repeated_enable_disable_watcher_registration_bounded(self) -> None:
        # Probe repeated cold enable/disable cycles; watcher slots are finite in CPython.
        st0 = _V16.stats() if hasattr(_V16, "stats") else {}
        for cycle in range(200):
            _V16.enable(warmup=1)
            def local_f(x: int, k: int = cycle) -> int:
                return x + k
            self.assertEqual(local_f(5), 5 + cycle)
            _V16.disable()
        _V16.enable(warmup=1)
        def final_f(x: int) -> int:
            return x + 1
        self.assertEqual(final_f(41), 42)
        self.assertTrue(_V16.is_enabled())
        st1 = _V16.stats() if hasattr(_V16, "stats") else {}
        self.assertIsInstance(st0, dict)
        self.assertIsInstance(st1, dict)


if __name__ == "__main__":
    unittest.main()
