import json
import math
import platform
import statistics
import sys
import time
import zlib

import cwheel_probe
import fluxjit


def loop_noargs(n: int) -> int:
    for i in range(n):
        cwheel_probe.noop_noargs()
    return n


def loop_meth_o(n: int, payload: bytes) -> int:
    for i in range(n):
        cwheel_probe.identity_o(payload)
    return n


def loop_fastcall0(n: int) -> int:
    for i in range(n):
        cwheel_probe.fast_noop0()
    return n


def loop_fastcall1(n: int, payload: bytes) -> int:
    for i in range(n):
        cwheel_probe.fast_first1(payload)
    return n


def loop_fastcall2(n: int, a: bytes, b: bytes) -> int:
    for i in range(n):
        cwheel_probe.fast_pick2(a, b)
    return n


def loop_zlib_crc32(n: int, payload: bytes) -> int:
    for i in range(n):
        zlib.crc32(payload)
    return n


def loop_math_fabs(n: int, x: float) -> float:
    acc = 0.0
    for i in range(n):
        acc += math.fabs(x)
    return acc


def measure_ns_per_call(fn, n_calls: int, repeats: int = 9, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / n_calls)
    return statistics.median(samples)


def main():
    N = 2_000_000
    payload = b"fluxjit_wheel_abi"
    payload2 = b"second_arg"

    optional_cases = []
    try:
        import xxhash

        globals()["_xxh64_intdigest"] = xxhash.xxh64_intdigest

        def loop_xxh64(n: int, buf: bytes) -> int:
            for i in range(n):
                _xxh64_intdigest(buf)
            return n

        optional_cases.append(("xxhash.xxh64_intdigest (C Wheel)", loop_xxh64, (N, payload), (64, payload)))
    except ImportError:
        pass

    try:
        import orjson

        globals()["_orjson_dumps"] = orjson.dumps
        doc = {"id": 42, "ok": True}

        def loop_orjson_dumps(n: int, obj) -> int:
            for i in range(n):
                _orjson_dumps(obj)
            return n

        optional_cases.append(("orjson.dumps (Rust PyO3 Wheel)", loop_orjson_dumps, (500_000, doc), (64, doc)))
    except ImportError:
        pass

    try:
        import msgspec

        globals()["_msgspec_encode"] = msgspec.json.encode
        doc2 = {"id": 42, "ok": True}

        def loop_msgspec_encode(n: int, obj) -> int:
            for i in range(n):
                _msgspec_encode(obj)
            return n

        optional_cases.append(("msgspec.json.encode (C Wheel)", loop_msgspec_encode, (500_000, doc2), (64, doc2)))
    except ImportError:
        pass

    cases = [
        ("METH_NOARGS (noop_noargs)", loop_noargs, (N,), (64,)),
        ("METH_O (identity_o)", loop_meth_o, (N, payload), (64, payload)),
        ("METH_FASTCALL 0-arg (fast_noop0)", loop_fastcall0, (N,), (64,)),
        ("METH_FASTCALL 1-arg (fast_first1)", loop_fastcall1, (N, payload), (64, payload)),
        ("METH_FASTCALL 2-arg (fast_pick2)", loop_fastcall2, (N, payload, payload2), (64, payload, payload2)),
        ("zlib.crc32 (Stdlib C METH_FASTCALL)", loop_zlib_crc32, (N, payload), (64, payload)),
        ("math.fabs (Unboxed libm fast-path)", loop_math_fabs, (N, -3.5), (64, -3.5)),
    ] + optional_cases

    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()} ({platform.machine()})")

    # 1. Measure stock CPython 3.14.7 (PEP 659 CALL_BUILTIN_O / CALL_BUILTIN_FAST)
    fluxjit.disable()
    py_ns = {}
    for label, fn, bench_args, warm_args in cases:
        for _ in range(4):
            fn(*warm_args)
        py_ns[label] = measure_ns_per_call(lambda f=fn, a=bench_args: f(*a), bench_args[0], repeats=7, warmup=2)

    # 2. Measure fluxjit direct C-wheel dispatch
    fluxjit.reset_stats()
    fluxjit.enable(warmup=4)
    jit_ns = {}
    compiled_flags = {}
    for label, fn, bench_args, warm_args in cases:
        for _ in range(6):
            fn(*warm_args)
        info = fluxjit.inspect(fn)
        compiled_flags[label] = info["compiled"]
        jit_ns[label] = measure_ns_per_call(lambda f=fn, a=bench_args: f(*a), bench_args[0], repeats=9, warmup=2)

    fluxjit.disable()

    print("\n=== Precompiled C-Wheel Call Overhead (ns / call, Lower is Better) ===")
    hdr = f"{'Calling Convention / Wheel':<38} | {'CPython 3.14':>12} | {'fluxjit':>10} | {'Speedup':>9} | {'JIT?':>5}"
    print(hdr)
    print("-" * len(hdr))
    for label, _, _, _ in cases:
        p = py_ns[label]
        j = jit_ns[label]
        print(f"{label:<38} | {p:>9.2f} ns | {j:>7.2f} ns | {p / j:>8.2f}x | {str(compiled_flags[label]):>5}")


if __name__ == "__main__":
    main()
