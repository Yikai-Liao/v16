import array
import ctypes
import json
import math
import os
import platform
import random
import statistics
import sys
import time

import fluxjit


class SlottedOrder:
    __slots__ = ("score", "bonus", "tag")

    def __init__(self, score: float, bonus: float, tag: int):
        self.score = score
        self.bonus = bonus
        self.tag = tag


class RegularOrder:
    def __init__(self, score: float, bonus: float, tag: int):
        self.score = score
        self.bonus = bonus
        self.tag = tag


class CppOrderStruct(ctypes.Structure):
    _fields_ = [
        ("score", ctypes.c_double),
        ("bonus", ctypes.c_double),
        ("tag", ctypes.c_int64),
    ]


def bitmix_loop(n: int) -> int:
    acc = 0
    for i in range(n):
        acc += (i * 3) ^ (i >> 1)
    return acc


def nested_grid(n: int, m: int) -> int:
    total = 0
    for i in range(n):
        for j in range(m):
            if (i + j) & 1:
                total += i * j
            else:
                total -= i + j
    return total


def trig_energy(n: int, step: float) -> float:
    acc = 0.0
    for i in range(n):
        x = i * step + 0.1
        acc += math.sin(x) * math.cos(x) + math.sqrt(x)
    return acc


def dot_buf(a, b) -> float:
    acc = 0.0
    for i in range(len(a)):
        acc += a[i] * b[i]
    return acc


def count_bytes_jit(buf: bytes, needle: int) -> int:
    return buf.count(needle)


def sort_slotted(items):
    items.sort(key=lambda o: o.score * 0.8 + o.bonus)
    return items


def sort_regular(items):
    items.sort(key=lambda o: o.score * 0.8 + o.bonus)
    return items


def measure_ms(fn, repeats: int = 9, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / 1e6)
    return statistics.median(samples)


def measure_in_place_sort_ms(master_list, sort_callable, repeats: int = 9, warmup: int = 2) -> float:
    for _ in range(warmup):
        w = list(master_list)
        sort_callable(w)
    batches = [list(master_list) for _ in range(repeats)]
    samples = []
    for batch in batches:
        t0 = time.perf_counter_ns()
        sort_callable(batch)
        t1 = time.perf_counter_ns()
        samples.append((t1 - t0) / 1e6)
    return statistics.median(samples)


def load_cpp_baseline():
    here = os.path.dirname(os.path.abspath(__file__))
    lib_path = os.path.join(here, "..", "build", "libbench_cpp_ref.dylib")
    if not os.path.exists(lib_path):
        lib_path = os.path.join(here, "..", "build", "libbench_cpp_ref.so")
    lib = ctypes.CDLL(lib_path)
    lib.cpp_bitmix_loop.argtypes = [ctypes.c_int64]
    lib.cpp_bitmix_loop.restype = ctypes.c_int64
    lib.cpp_nested_grid.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.cpp_nested_grid.restype = ctypes.c_int64
    lib.cpp_trig_energy.argtypes = [ctypes.c_int64, ctypes.c_double]
    lib.cpp_trig_energy.restype = ctypes.c_double
    lib.cpp_dot_f64_scalar.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_size_t,
    ]
    lib.cpp_dot_f64_scalar.restype = ctypes.c_double
    lib.cpp_count_byte_scalar.argtypes = [
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_uint8,
    ]
    lib.cpp_count_byte_scalar.restype = ctypes.c_size_t
    lib.cpp_init_order_ptrs.argtypes = [
        ctypes.POINTER(CppOrderStruct),
        ctypes.POINTER(ctypes.POINTER(CppOrderStruct)),
        ctypes.c_size_t,
    ]
    lib.cpp_init_order_ptrs.restype = None
    lib.cpp_stable_sort_with_callback.argtypes = [
        ctypes.POINTER(ctypes.POINTER(CppOrderStruct)),
        ctypes.c_size_t,
    ]
    lib.cpp_stable_sort_with_callback.restype = None
    return lib


def main():
    cpp = load_cpp_baseline()
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()} ({platform.machine()})")

    N_BITMIX = 2_000_000
    N_GRID = 800
    N_TRIG = 500_000
    N_DOT = 200_000
    N_SORT = 100_000

    arr_a = array.array("d", [(i % 97) * 0.125 + 0.5 for i in range(N_DOT)])
    arr_b = array.array("d", [(i % 53) * 0.25 - 1.0 for i in range(N_DOT)])
    ptr_a = (ctypes.c_double * N_DOT).from_buffer(arr_a)
    ptr_b = (ctypes.c_double * N_DOT).from_buffer(arr_b)

    payload_2mb = (b"fluxjit_highway_velori_swar_scan_line_\n" * 53_800)[: 2 * 1024 * 1024]

    rng = random.Random(20261205)
    raw_pairs = [(rng.uniform(-1000.0, 1000.0), rng.uniform(-50.0, 50.0), idx) for idx in range(N_SORT)]
    slotted_master = [SlottedOrder(s, b, t) for s, b, t in raw_pairs]
    regular_master = [RegularOrder(s, b, t) for s, b, t in raw_pairs]

    cpp_structs = (CppOrderStruct * N_SORT)(*[CppOrderStruct(s, b, t) for s, b, t in raw_pairs])
    PtrArrayType = ctypes.POINTER(CppOrderStruct) * N_SORT
    work_ptrs = PtrArrayType()

    # 1. Stock CPython 3.14.7
    fluxjit.disable()
    ref_bitmix = bitmix_loop(N_BITMIX)
    ref_grid = nested_grid(N_GRID, N_GRID)
    ref_trig = trig_energy(N_TRIG, 0.0001)
    ref_dot = dot_buf(arr_a, arr_b)
    ref_cnt = payload_2mb.count(ord("\n"))

    py_bitmix_ms = measure_ms(lambda: bitmix_loop(N_BITMIX), repeats=5, warmup=2)
    py_grid_ms = measure_ms(lambda: nested_grid(N_GRID, N_GRID), repeats=5, warmup=2)
    py_trig_ms = measure_ms(lambda: trig_energy(N_TRIG, 0.0001), repeats=5, warmup=2)
    py_dot_ms = measure_ms(lambda: dot_buf(arr_a, arr_b), repeats=7, warmup=2)
    py_cnt_ms = measure_ms(lambda: payload_2mb.count(ord("\n")), repeats=15, warmup=3)
    py_sort_slot_ms = measure_in_place_sort_ms(
        slotted_master, lambda w: w.sort(key=lambda o: o.score * 0.8 + o.bonus), repeats=7, warmup=2
    )
    py_sort_reg_ms = measure_in_place_sort_ms(
        regular_master, lambda w: w.sort(key=lambda o: o.score * 0.8 + o.bonus), repeats=7, warmup=2
    )

    # 2. AppleClang -O3 C++20 baseline (pure C++ execution, zero ctypes unpacking inside timer!)
    assert cpp.cpp_bitmix_loop(N_BITMIX) == ref_bitmix
    assert cpp.cpp_nested_grid(N_GRID, N_GRID) == ref_grid
    assert abs(cpp.cpp_trig_energy(N_TRIG, 0.0001) - ref_trig) < 1e-6
    assert abs(cpp.cpp_dot_f64_scalar(ptr_a, ptr_b, N_DOT) - ref_dot) < 1e-6
    assert cpp.cpp_count_byte_scalar(payload_2mb, len(payload_2mb), ord("\n")) == ref_cnt

    cpp_bitmix_ms = measure_ms(lambda: cpp.cpp_bitmix_loop(N_BITMIX), repeats=11, warmup=3)
    cpp_grid_ms = measure_ms(lambda: cpp.cpp_nested_grid(N_GRID, N_GRID), repeats=11, warmup=3)
    cpp_trig_ms = measure_ms(lambda: cpp.cpp_trig_energy(N_TRIG, 0.0001), repeats=9, warmup=3)
    cpp_dot_ms = measure_ms(lambda: cpp.cpp_dot_f64_scalar(ptr_a, ptr_b, N_DOT), repeats=15, warmup=3)
    cpp_cnt_ms = measure_ms(lambda: cpp.cpp_count_byte_scalar(payload_2mb, len(payload_2mb), ord("\n")), repeats=15, warmup=3)

    cpp_sort_samples = []
    for i in range(11):
        cpp.cpp_init_order_ptrs(cpp_structs, work_ptrs, N_SORT)
        t0 = time.perf_counter_ns()
        cpp.cpp_stable_sort_with_callback(work_ptrs, N_SORT)
        t1 = time.perf_counter_ns()
        if i >= 2:
            cpp_sort_samples.append((t1 - t0) / 1e6)
    cpp_sort_ms = statistics.median(cpp_sort_samples)

    # 3. fluxjit (Python 3.14.7 + Unified64 + Google Highway 1.4 NEON)
    fluxjit.reset_stats()
    fluxjit.enable(warmup=4)
    for _ in range(6):
        bitmix_loop(64)
        nested_grid(8, 8)
        trig_energy(32, 0.0001)
        dot_buf(arr_a, arr_b)
        count_bytes_jit(payload_2mb, ord("\n"))
        sort_slotted(list(slotted_master[:64]))
        sort_regular(list(regular_master[:64]))

    assert bitmix_loop(N_BITMIX) == ref_bitmix
    assert nested_grid(N_GRID, N_GRID) == ref_grid
    assert abs(trig_energy(N_TRIG, 0.0001) - ref_trig) < 1e-6
    assert abs(dot_buf(arr_a, arr_b) - ref_dot) < 1e-6
    assert count_bytes_jit(payload_2mb, ord("\n")) == ref_cnt

    chk_slot = list(slotted_master)
    chk_slot_ref = list(slotted_master)
    chk_slot_ref.sort(key=lambda o: o.score * 0.8 + o.bonus)
    sort_slotted(chk_slot)
    assert [o.tag for o in chk_slot] == [o.tag for o in chk_slot_ref]

    jit_bitmix_ms = measure_ms(lambda: bitmix_loop(N_BITMIX), repeats=11, warmup=3)
    jit_grid_ms = measure_ms(lambda: nested_grid(N_GRID, N_GRID), repeats=11, warmup=3)
    jit_trig_ms = measure_ms(lambda: trig_energy(N_TRIG, 0.0001), repeats=9, warmup=3)
    jit_dot_ms = measure_ms(lambda: dot_buf(arr_a, arr_b), repeats=15, warmup=3)
    jit_cnt_ms = measure_ms(lambda: count_bytes_jit(payload_2mb, ord("\n")), repeats=15, warmup=3)
    jit_sort_slot_ms = measure_in_place_sort_ms(slotted_master, sort_slotted, repeats=9, warmup=2)
    jit_sort_reg_ms = measure_in_place_sort_ms(regular_master, sort_regular, repeats=9, warmup=2)

    fluxjit.disable()

    rows = [
        ("bitmix_loop (2M int64)", py_bitmix_ms, jit_bitmix_ms, cpp_bitmix_ms),
        ("nested_grid (800x800 branch)", py_grid_ms, jit_grid_ms, cpp_grid_ms),
        ("trig_energy (500K sin/cos/sqrt)", py_trig_ms, jit_trig_ms, cpp_trig_ms),
        ("dot_buf (200K f64 PEP 3118)", py_dot_ms, jit_dot_ms, cpp_dot_ms),
        ("bytes.count (2MB Highway/SWAR)", py_cnt_ms, jit_cnt_ms, cpp_cnt_ms),
        ("list.sort (__slots__ 100K key)", py_sort_slot_ms, jit_sort_slot_ms, cpp_sort_ms),
        ("list.sort (__dict__ 100K key)", py_sort_reg_ms, jit_sort_reg_ms, cpp_sort_ms),
    ]

    print("\n=== Apple M4 Pure Execution Median Latency & Speedup ===")
    header = f"{'Workload':<32} | {'CPython 3.14':>12} | {'fluxjit':>10} | {'C++20 -O3':>10} | {'vs CPython':>10} | {'vs C++ -O3':>10}"
    print(header)
    print("-" * len(header))
    for name, py_t, jit_t, cpp_t in rows:
        sp = py_t / jit_t
        vs_cpp = cpp_t / jit_t
        print(f"{name:<32} | {py_t:>9.3f} ms | {jit_t:>7.3f} ms | {cpp_t:>7.3f} ms | {sp:>9.2f}x | {vs_cpp:>9.2f}x")

    print("\nfluxjit Runtime Telemetry:", json.dumps(fluxjit.stats(), indent=2))
    print("Top Bailouts:", fluxjit.top_bailouts())


if __name__ == "__main__":
    main()
