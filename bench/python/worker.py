# SPDX-License-Identifier: MIT
"""Authoritative 5-Regime / 13-Case Benchmark Worker for V16 Python 3.15+ JIT.

Managed portably via `uv` (`pyproject.toml` + `uv.lock`) and `nanobind` (`v16._bench_ref`).
Covers orthogonal compiler/runtime failure modes within a fast (<20s local / <35s CI) budget:
  1. awfy_oop     : DeltaBlue (megamorphic/polymorphic constraints), 6-Way PolyScheduler (4-way PIC + megamorphic), Bounce+Towers (field unboxing & linked stacks) [calls / latency]
  2. numeric_loops: CLBG N-Body, CLBG Spectral-Norm, PolyBench Jacobi-2D stencil [calls / latency]
  3. control_alloc: CLBG BinaryTrees + AWFY Storage, CLBG Fannkuch-Redux, AWFY Sieve + Queens [calls / latency]
  4. simd_buffers : PEP 3118 Highway Dot over two 80,000-element f64 buffers (1.28 MB/call) [bytes / throughput]
  5. data_runtime : AWFY Pure-Python JSON Parser, Slotted Keyed Sort [calls / latency]
  6. jit_lifecycle: Cold Compile + Warmup Tax Gate (fresh FunctionType codegen per batch) [calls / latency]
"""

import array
import hashlib
import math
import pathlib
import random
import sys
import types

# Allow intra-suite sibling imports (`from benchmark import Benchmark`) inside vendored AWFY files.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "suites" / "awfy"))

import benchkit
import bounce as awfy_bounce_mod
import deltablue as awfy_deltablue_mod
import json_bench as awfy_json_mod
import nbody as awfy_nbody_mod
import queens as awfy_queens_mod
import sieve as awfy_sieve_mod
import som.random as awfy_random_mod
import storage as awfy_storage_mod
import towers as awfy_towers_mod
import v16
from v16 import _bench_ref


def _hex_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def _reset_v16_stats() -> None:
    if hasattr(v16, "reset_stats"):
        v16.reset_stats()
    else:
        v16.stats(reset=True)


class SlottedOrder:
    __slots__ = ("score", "bonus", "tag")

    def __init__(self, score: float, bonus: float, tag: int) -> None:
        self.score = score
        self.bonus = bonus
        self.tag = tag

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SlottedOrder) and (
            self.tag == other.tag and self.score == other.score and self.bonus == other.bonus
        )


# ----------------------------------------------------------------------------
# 1. Polymorphic 6-Subclass Scheduler (tests 4-way PIC + megamorphic dispatch)
# ----------------------------------------------------------------------------
class TaskBase:
    def step(self, pkt: int, state: int) -> int:
        return pkt + state


class IdleTask(TaskBase):
    def step(self, pkt: int, state: int) -> int:
        return (state ^ pkt) + 1


class WorkerTask(TaskBase):
    def step(self, pkt: int, state: int) -> int:
        return (state * 3 + pkt) & 0xFFFFF


class HandlerATask(TaskBase):
    def step(self, pkt: int, state: int) -> int:
        return (state + (pkt << 1)) ^ 0x5A


class HandlerBTask(TaskBase):
    def step(self, pkt: int, state: int) -> int:
        return (state + (pkt >> 1)) ^ 0xA5


class DeviceATask(TaskBase):
    def step(self, pkt: int, state: int) -> int:
        return (state - pkt) & 0xFFFFF


class DeviceBTask(TaskBase):
    def step(self, pkt: int, state: int) -> int:
        return (state ^ (pkt * 7)) & 0xFFFFF


def run_poly_scheduler(tasks: list, rounds: int, seed_bias: int) -> int:
    state = seed_bias & 0xFFFF
    nt = len(tasks)
    for r in range(rounds):
        pkt = (r * 17 + state) & 0xFFF
        t = tasks[(r + pkt) % nt]
        state = t.step(pkt, state)
    return state


# ----------------------------------------------------------------------------
# 2. Numeric & Stencil Kernels (CLBG Spectral-Norm & PolyBench Jacobi-2D)
# ----------------------------------------------------------------------------
def _eval_a(i: int, j: int) -> float:
    ij = i + j
    return 1.0 / (ij * (ij + 1) * 0.5 + i + 1.0)


def _eval_a_times_u(u: list[float], out: list[float], n: int) -> None:
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += _eval_a(i, j) * u[j]
        out[i] = s


def _eval_at_times_u(u: list[float], out: list[float], n: int) -> None:
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += _eval_a(j, i) * u[j]
        out[i] = s


def run_spectral_norm(n: int, u0: float) -> float:
    u = [u0] * n
    v = [0.0] * n
    tmp = [0.0] * n
    for _ in range(4):
        _eval_a_times_u(u, tmp, n)
        _eval_at_times_u(tmp, v, n)
        _eval_a_times_u(v, tmp, n)
        _eval_at_times_u(tmp, u, n)
    v_bv = 0.0
    vv = 0.0
    for i in range(n):
        v_bv += u[i] * v[i]
        vv += v[i] * v[i]
    return math.sqrt(v_bv / vv)


def run_jacobi_2d(steps: int, n: int, bias: float) -> float:
    a = [[(i * (j + 2.0) + bias) / n for j in range(n)] for i in range(n)]
    b = [[(i * (j + 3.0) + bias) / n for j in range(n)] for i in range(n)]
    for _ in range(steps):
        for i in range(1, n - 1):
            ai = a[i]
            aim1 = a[i - 1]
            aip1 = a[i + 1]
            bi = b[i]
            for j in range(1, n - 1):
                bi[j] = 0.2 * (ai[j] + ai[j - 1] + ai[j + 1] + aip1[j] + aim1[j])
        for i in range(1, n - 1):
            ai = a[i]
            bi = b[i]
            bim1 = b[i - 1]
            bip1 = b[i + 1]
            for j in range(1, n - 1):
                ai[j] = 0.2 * (bi[j] + bi[j - 1] + bi[j + 1] + bip1[j] + bim1[j])
    return a[n // 2][n // 2] + a[n // 3][n // 3]


# ----------------------------------------------------------------------------
# 3. CLBG BinaryTrees + Fannkuch-Redux
# ----------------------------------------------------------------------------
def _make_py_tree(depth: int, item: int):
    if depth == 0:
        return (item, None, None)
    return (item, _make_py_tree(depth - 1, item * 2 - 1), _make_py_tree(depth - 1, item * 2))


def _check_py_tree(node) -> int:
    item, left, right = node
    if left is None:
        return item
    return item + _check_py_tree(left) - _check_py_tree(right)


def run_storage_and_trees(seed_val: int) -> int:
    rng = awfy_random_mod.Random()
    rng._seed = (74755 + (seed_val % 4093)) & 65535
    st = awfy_storage_mod.Storage()
    st._count = 0
    st._build_tree_depth(6, rng)
    t_sum = _check_py_tree(_make_py_tree(8, (seed_val % 97) + 1))
    return st._count + t_sum


def run_fannkuch_redux(n: int, rot: int) -> int:
    perm1 = [(i + rot) % n for i in range(n)]
    count = [0] * n
    max_flips = 0
    checksum = 0
    r = n
    sign = 1
    while True:
        while r != 1:
            count[r - 1] = r
            r -= 1
        perm = perm1[:]
        f = perm[0]
        if f != 0:
            flips = 0
            while f != 0:
                perm[: f + 1] = perm[f::-1]
                flips += 1
                f = perm[0]
            if flips > max_flips:
                max_flips = flips
            checksum += flips if sign > 0 else -flips
        while True:
            if r == n:
                return (checksum << 8) ^ max_flips
            p0 = perm1[0]
            i = 0
            while i < r:
                perm1[i] = perm1[i + 1]
                i += 1
            perm1[r] = p0
            count[r] -= 1
            if count[r] > 0:
                break
            r += 1
        sign = -sign


def dot_buf(a, b) -> float:
    acc = 0.0
    for i in range(len(a)):
        acc += a[i] * b[i]
    return acc


def sort_slotted(items):
    items.sort(key=lambda o: o.score * 0.8 + o.bonus)
    return items


def _cold_template(n: int, bias: int) -> int:
    acc = 0
    for i in range(n):
        if (i & 3) == 0:
            acc += (i + bias) * 5
        else:
            acc ^= i + bias
    return acc


# ----------------------------------------------------------------------------
# Kernel Wrappers Speaking benchkit.ipc.v1
# ----------------------------------------------------------------------------
class CallableKernel:
    def __init__(self, col: str, fn, warmup_runs: int = 3) -> None:
        self.mode = col.split("/", 1)[0]
        self.fn = fn
        v16.disable()
        self.expected = self.fn()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for _ in range(warmup_runs):
                self.fn()
        self.last = None

    def restore(self, batch: int) -> None:
        pass

    def run_batch(self, batch: int) -> None:
        f = self.fn
        val = None
        for _ in range(batch):
            val = f()
        self.last = val

    def verify(self, batch: int) -> benchkit.VerifyResult:
        if self.last != self.expected:
            return benchkit.VerifyResult(
                ok=False, digest="", error=f"Oracle mismatch: {self.last!r} != {self.expected!r}"
            )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=_hex_digest(repr(self.last)), aux=aux)


class DotBufferKernel:
    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        n = 80_000
        bias = (seed % 89) * 0.0625
        self.arr_a = array.array("d", [((i % 97) * 0.125 + 0.5 + bias) for i in range(n)])
        self.arr_b = array.array("d", [((i % 53) * 0.25 - 1.0) for i in range(n)])
        v16.disable()
        self.expected = f"{dot_buf(self.arr_a, self.arr_b):.4f}"
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for _ in range(4):
                dot_buf(self.arr_a, self.arr_b)
        self.last = ""

    def restore(self, batch: int) -> None:
        pass

    def run_batch(self, batch: int) -> None:
        a, b = self.arr_a, self.arr_b
        res = 0.0
        if self.mode == "cpp-o3":
            fn = _bench_ref.dot_f64_scalar
            for _ in range(batch):
                res = fn(a, b)
        else:
            for _ in range(batch):
                res = dot_buf(a, b)
        self.last = f"{float(res):.4f}"

    def verify(self, batch: int) -> benchkit.VerifyResult:
        if self.last != self.expected:
            return benchkit.VerifyResult(
                ok=False, digest="", error=f"dot mismatch: {self.last} != {self.expected}"
            )
        return benchkit.VerifyResult(ok=True, digest=_hex_digest(self.last))


class SortKernel:
    N = 15_000

    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        rng = random.Random(20261206 + int(seed))
        pairs = [(rng.uniform(-1000.0, 1000.0), rng.uniform(-50.0, 50.0), idx) for idx in range(self.N)]
        self.master = [SlottedOrder(s, b, t) for s, b, t in pairs]
        self.cpp_batch = _bench_ref.OrderBatch(pairs, 1) if self.mode == "cpp-o3" else None
        self.work_lists: list[list[SlottedOrder]] = []

        v16.disable()
        ref = list(self.master)
        ref.sort(key=lambda o: o.score * 0.8 + o.bonus)
        self.expected = [
            ref[0].tag,
            ref[self.N // 2].tag,
            ref[-1].tag,
            sum(o.tag * (i + 1) for i, o in enumerate(ref[:128])),
        ]
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=3)
            for _ in range(6):
                sort_slotted(list(self.master[:256]))

    def restore(self, batch: int) -> None:
        if self.cpp_batch is not None:
            self.cpp_batch.reset(batch)
        else:
            self.work_lists = [list(self.master) for _ in range(batch)]

    def run_batch(self, batch: int) -> None:
        if self.cpp_batch is not None:
            self.cpp_batch.sort_all()
        else:
            for lst in self.work_lists:
                sort_slotted(lst)

    def verify(self, batch: int) -> benchkit.VerifyResult:
        if self.cpp_batch is not None:
            got = list(self.cpp_batch.summary_tags())
        else:
            lst = self.work_lists[-1]
            got = [
                lst[0].tag,
                lst[self.N // 2].tag,
                lst[-1].tag,
                sum(o.tag * (i + 1) for i, o in enumerate(lst[:128])),
            ]
        if got != self.expected:
            return benchkit.VerifyResult(
                ok=False, digest="", error=f"sort mismatch: {got} != {self.expected}"
            )
        return benchkit.VerifyResult(ok=True, digest=_hex_digest(repr(got)))


class ColdCompileKernel:
    """Forces fresh bytecode analysis + FlatSSA + RegAlloc + codegen inside every call."""

    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        self.bias = int((seed % 997) + 3)
        self.n = 4_000
        v16.disable()
        self.expected = _cold_template(self.n, self.bias)
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=1)
        self.fresh_fns: list = []
        self.last = 0

    def restore(self, batch: int) -> None:
        code = _cold_template.__code__
        self.fresh_fns = [
            types.FunctionType(
                code.replace(co_name=f"_cold_{i}"),
                globals(),
                f"_cold_{i}",
                None,
                None,
            )
            for i in range(batch)
        ]
        for fn in self.fresh_fns:
            fn.__annotations__ = {"n": int, "bias": int, "return": int}

    def run_batch(self, batch: int) -> None:
        n, b = self.n, self.bias
        val = 0
        for fn in self.fresh_fns:
            fn(16, b)
            fn(16, b)
            val = fn(n, b)
        self.last = int(val)

    def verify(self, batch: int) -> benchkit.VerifyResult:
        if self.last != self.expected:
            return benchkit.VerifyResult(ok=False, digest="", error="cold compile mismatch")
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            if st.get("compiled_functions", 0) < 1:
                return benchkit.VerifyResult(ok=False, digest="", error="cold gate did not compile")
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
        return benchkit.VerifyResult(ok=True, digest=_hex_digest(str(self.last)), aux=aux)


def main() -> int:
    py_cols = ["v16/serial", "cpython/serial"]
    tri_cols = ["v16/serial", "cpython/serial", "cpp-o3/serial"]
    reg = benchkit.Registry(flags="-O3 + Highway + DCT8 + unipar")

    # 1. AWFY Polymorphic OOP & PIC
    def make_deltablue(col: str, seed: int):
        n = 50 + int(seed % 17)

        def run():
            awfy_deltablue_mod._Planner.chain_test(n)
            awfy_deltablue_mod._Planner.projection_test(n)
            return n * 101

        return CallableKernel(col, run, warmup_runs=3)

    def make_poly_sched(col: str, seed: int):
        tasks = [
            IdleTask(),
            WorkerTask(),
            HandlerATask(),
            HandlerBTask(),
            DeviceATask(),
            DeviceBTask(),
        ]
        bias = int((seed % 4093) + 7)
        return CallableKernel(col, lambda: run_poly_scheduler(tasks, 4_000, bias))

    def make_bounce_towers(col: str, seed: int):
        s_init = (74755 + int(seed % 4093)) & 65535
        disks = 11 + int(seed & 1)

        def run():
            rng = awfy_random_mod.Random()
            rng._seed = s_init
            balls = [awfy_bounce_mod.Ball(rng) for _ in range(100)]
            bounces = 0
            for _ in range(40):
                for ball in balls:
                    if ball.bounce():
                        bounces += 1
            tw = awfy_towers_mod.Towers()
            tw._piles = [None, None, None]
            tw._build_tower_at(0, disks)
            tw._moves_done = 0
            tw._move_disks(disks, 0, 1)
            return bounces * 100_000 + tw._moves_done

        return CallableKernel(col, run)

    reg.add_case(
        benchkit.CaseDef(
            id="awfy_oop/deltablue@serial",
            operation="awfy_oop",
            axes={"workload": "deltablue"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_deltablue,
        )
    )
    reg.add_case(
        benchkit.CaseDef(
            id="awfy_oop/poly_scheduler@serial",
            operation="awfy_oop",
            axes={"workload": "poly_scheduler"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_poly_sched,
        )
    )
    reg.add_case(
        benchkit.CaseDef(
            id="awfy_oop/bounce_towers@serial",
            operation="awfy_oop",
            axes={"workload": "bounce_towers"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_bounce_towers,
        )
    )

    # 2. CLBG & PolyBench Numeric Loops
    def make_nbody(col: str, seed: int):
        dt = 0.01 + (seed % 19) * 1e-5

        def run():
            sys_nb = awfy_nbody_mod.NBodySystem()
            for _ in range(1_500):
                sys_nb.advance(dt)
            return f"{sys_nb.energy():.7f}"

        return CallableKernel(col, run)

    def make_spectral(col: str, seed: int):
        n = 48 + int(seed % 7)
        u0 = 1.0 + (seed % 13) * 0.05
        return CallableKernel(col, lambda: f"{run_spectral_norm(n, u0):.7f}")

    def make_jacobi(col: str, seed: int):
        bias = (seed % 23) * 0.125
        return CallableKernel(col, lambda: f"{run_jacobi_2d(6, 40, bias):.6f}")

    reg.add_case(
        benchkit.CaseDef(
            id="numeric_loops/clbg_nbody@serial",
            operation="numeric_loops",
            axes={"workload": "clbg_nbody"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_nbody,
        )
    )
    reg.add_case(
        benchkit.CaseDef(
            id="numeric_loops/clbg_spectral_norm@serial",
            operation="numeric_loops",
            axes={"workload": "clbg_spectral_norm"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_spectral,
        )
    )
    reg.add_case(
        benchkit.CaseDef(
            id="numeric_loops/polybench_jacobi2d@serial",
            operation="numeric_loops",
            axes={"workload": "polybench_jacobi2d"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_jacobi,
        )
    )

    # 3. CLBG & AWFY Recursion / Allocation / CFG
    def make_storage_trees(col: str, seed: int):
        s = int(seed)
        return CallableKernel(col, lambda: run_storage_and_trees(s))

    def make_fannkuch(col: str, seed: int):
        rot = int(seed % 7)
        return CallableKernel(col, lambda: run_fannkuch_redux(7, rot))

    def make_sieve_queens(col: str, seed: int):
        sz = 4_500 + int(seed % 251)

        def run():
            primes = awfy_sieve_mod.Sieve._sieve([True] * sz, sz)
            q_ok = 1 if awfy_queens_mod.Queens().benchmark() else 0
            return primes * 10 + q_ok

        return CallableKernel(col, run)

    reg.add_case(
        benchkit.CaseDef(
            id="control_alloc/storage_binarytrees@serial",
            operation="control_alloc",
            axes={"workload": "storage_binarytrees"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_storage_trees,
        )
    )
    reg.add_case(
        benchkit.CaseDef(
            id="control_alloc/clbg_fannkuch@serial",
            operation="control_alloc",
            axes={"workload": "clbg_fannkuch"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_fannkuch,
        )
    )
    reg.add_case(
        benchkit.CaseDef(
            id="control_alloc/sieve_queens@serial",
            operation="control_alloc",
            axes={"workload": "sieve_queens"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_sieve_queens,
        )
    )

    # 4. Data / SIMD / Parser / Sort
    def make_awfy_json(col: str, seed: int):
        req_id = 4 + int(seed % 997)
        doc_str = (
            '{"head":{"requestCounter":'
            + str(req_id)
            + '},"operations":[["destroy","w54"],["set","w2",{"activeControl":"w99"}],'
            + '["create","w95","rwt.widgets.Composite",{"parent":"w53","style":["NONE"],"bounds":[0,0,1008,586],"children":["w96","w97"],"tabIndex":-1}],'
            + '["create","w98","rwt.widgets.Text",{"text":"TableViewer\\\\nLine2","activeKeys":["#13","#27"],"enabled":true,"nullField":null}]]}'
        )

        def run():
            val = awfy_json_mod._Parser(doc_str).parse()
            rc = int(val.as_object().get("head").as_object().get("requestCounter").as_string())
            ops = val.as_object().get("operations").as_array().size()
            return rc * 100 + ops

        return CallableKernel(col, run)

    # 4. PEP 3118 SIMD Buffer Bandwidth (two 80,000-element f64 arrays = 1,280,000 bytes read/call)
    reg.add_case(
        benchkit.CaseDef(
            id="simd_buffers/pep3118_dot@serial",
            operation="simd_buffers",
            axes={"workload": "pep3118_dot"},
            work_units=80_000 * 16,
            unit="bytes",
            columns=tri_cols,
            prepare=lambda col, seed: DotBufferKernel(col, seed),
        )
    )

    # 5. Data Runtime (AWFY JSON Parser & Keyed Sort)
    reg.add_case(
        benchkit.CaseDef(
            id="data_runtime/awfy_json_parser@serial",
            operation="data_runtime",
            axes={"workload": "awfy_json_parser"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_awfy_json,
        )
    )
    reg.add_case(
        benchkit.CaseDef(
            id="data_runtime/keyed_sort@serial",
            operation="data_runtime",
            axes={"workload": "keyed_sort"},
            work_units=1,
            unit="calls",
            columns=tri_cols,
            prepare=lambda col, seed: SortKernel(col, seed),
        )
    )

    # 6. Cold Compile + Warmup Gate
    reg.add_case(
        benchkit.CaseDef(
            id="jit_lifecycle/cold_compile_gate@serial",
            operation="jit_lifecycle",
            axes={"workload": "cold_compile_gate"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=lambda col, seed: ColdCompileKernel(col, seed),
        )
    )

    return reg.run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
