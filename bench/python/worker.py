# SPDX-License-Identifier: MIT
import argparse
import importlib.util
import sys
import sysconfig
import time

import benchkit
from suites._registry import cases_for_lane


def smoke(lane):
    started = time.perf_counter()
    cases = cases_for_lane(lane, pr=True)
    peers = importlib.util.find_spec("v16._bench_ref") is not None
    for case in cases:
        digests = []
        for seed in (1, 99991):
            expected = None
            for col in case.descriptor().columns:
                if col.startswith("cpp-o3/") and not peers:
                    continue
                kernel = case.prepare(col, seed)
                kernel.restore(1)
                kernel.run_batch(1)
                result = kernel.verify(1)
                kernel.close()
                assert result.ok, result.error
                if expected is None:
                    expected = result.digest
                assert result.digest == expected, (case.id, col, seed)
            digests.append(expected)
        assert digests[0] != digests[1], f"seed canary: {case.id}"
        print(f"[OK] {case.id} parity=all seeds=1,99991")
    print(f"cases={len(cases)} lane={lane} elapsed_s={time.perf_counter() - started:.6f}")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--lane", choices=("py315", "py315t"),
                        default="py315t" if sysconfig.get_config_var("Py_GIL_DISABLED") else "py315")
    args = parser.parse_args()
    if args.smoke or not args.worker:
        return smoke(args.lane)
    registry = benchkit.Registry(flags="-O3 + Highway; dual-ABI")
    for case in cases_for_lane(args.lane):
        registry.add_case(case.descriptor())
    return registry.run_cli(["--worker"])


if __name__ == "__main__":
    raise SystemExit(main())
