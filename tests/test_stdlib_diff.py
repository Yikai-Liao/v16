# SPDX-License-Identifier: MIT
"""Layer B: Real-World Python Stdlib & CPython 3.15 Lib/test Differential Harness.

Mode 1 (zero-network): compares real CPython 3.15 stdlib workloads in isolated subprocesses
under stock CPython vs `v16.enable(warmup=1)` (bit/type/exception parity, zero refcount
drift, `v16.is_enabled()`, native kernel compilation). Mode 2 (`--cpython-lib-test PATH` or
`V16_CPYTHON_LIB_TEST`): diffs curated CPython 3.15 `Lib/test` modules per test id.
"""
from __future__ import annotations

import _pydecimal, abc, argparse, bisect, collections, contextlib, dataclasses, decimal, difflib, enum
import fractions, functools, gc, heapq, ipaddress, json, math, os, re, statistics, struct
import subprocess, sys, tempfile, time, tomllib, unittest
from pathlib import Path
from typing import Any

CURATED_MODULES: tuple[str, ...] = (
    "test_decorators", "test_class", "test_super", "test_int", "test_float",
    "test_bool", "test_scope", "test_iter", "test_list", "test_dict",
    "test_exceptions", "test_descr",
)
_MOD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_IMMORTAL = (int, float, bool, str, bytes, type(None))

def _canon(v: Any) -> Any:
    t = type(v)
    if v is None or t in (bool, int, str): return [t.__name__, v]
    if t is float: return ["float", "nan" if math.isnan(v) else struct.pack("!d", v).hex()]
    if t is bytes: return ["bytes", v.hex()]
    if t in (list, tuple): return [t.__name__, [_canon(x) for x in v]]
    if t is dict: return ["dict", [[_canon(k), _canon(val)] for k, val in v.items()]]
    if t in (set, frozenset): return [t.__name__, sorted((_canon(x) for x in v), key=json.dumps)]
    if isinstance(v, fractions.Fraction): return [t.__qualname__, v.numerator, v.denominator]
    if isinstance(v, decimal.Decimal): return [t.__qualname__, str(v)]
    if isinstance(v, enum.Enum): return [t.__qualname__, v.name, _canon(v.value)]
    return [t.__qualname__, int(v)] if isinstance(v, int) else [t.__qualname__, repr(v)]

def _check_rc(label: str, objs: tuple[Any, ...], fn: Any, runs: int = 4) -> tuple[list[Any], list[str]]:
    gc.collect()
    rc0, out = [sys.getrefcount(o) for o in objs], []
    for _ in range(runs):
        try:
            r = fn(); out.append(["val", _canon(r)]); del r
        except BaseException as exc:
            out.append(["exc", type(exc).__qualname__])
    gc.collect()
    leaks = [f"{label}[{i}]({type(o).__name__}):{a}->{b}"
             for i, (o, a, b) in enumerate(zip(objs, rc0, [sys.getrefcount(o) for o in objs]))
             if not isinstance(o, _IMMORTAL) and a != b]
    return out, leaks

def _run_scenarios(use_jit: bool) -> dict[str, Any]:
    v16_mod = None
    if use_jit:
        import v16 as v16_mod  # noqa: PLC0415 - keep baseline stock subprocess free of v16 import side effects
        v16_mod.enable(warmup=1)
    scenarios: dict[str, Any] = {}
    leaks_all: list[str] = []
    def record(name: str, objs: tuple[Any, ...], fn: Any, runs: int = 4) -> None:
        out, leaks = _check_rc(name, objs, fn, runs=runs)
        scenarios[name] = out
        leaks_all.extend(leaks)
    def hot_sum_sq(n: int) -> int:
        acc = 0
        for i in range(n): acc += i * i
        return acc
    def hot_poly(x: int, y: int) -> int: return (x * 3 + y * 5) ^ (x - y)
    hot_fns = [("hot_sum_sq", hot_sum_sq), ("hot_poly", hot_poly)]
    record("hot_kernels", (hot_sum_sq, hot_poly), lambda: (hot_sum_sq(24), hot_poly(17, 9)), runs=6)
    # 1. functools: wraps, lru_cache, singledispatch, total_ordering, partial
    def tag(fn: Any) -> Any:
        @functools.wraps(fn)
        def inner(*a: Any, **kw: Any) -> Any: return fn(*a, **kw) + 1
        return inner
    @functools.lru_cache(maxsize=16)
    @tag
    def fib_off(n: int) -> int: return n if n < 2 else fib_off(n - 1) + fib_off(n - 2)
    @functools.singledispatch
    def encode(v: Any) -> Any: return ("other", repr(v))
    encode.register(int, lambda v: ("int", hot_poly(v, 3)))
    encode.register(float, lambda v: ("float", round(v * 2.0, 4)))
    @functools.total_ordering
    class Box:
        def __init__(self, v: int) -> None: self.v = v
        def __eq__(self, o: object) -> bool: return isinstance(o, Box) and self.v == o.v
        def __lt__(self, o: object) -> bool: return self.v < o.v if isinstance(o, Box) else NotImplemented
    p_add, boxes = functools.partial(hot_poly, 11), (Box(2), Box(5))
    record("functools", (fib_off, encode, p_add, boxes), lambda: (
        fib_off(8), fib_off.__name__, encode(6), encode(1.25), encode("hi"),
        boxes[0] <= boxes[1], boxes[1] >= boxes[0], p_add(4),
    ))
    # 2. dataclasses: slots, frozen, order, inheritance, default_factory, __post_init__
    @dataclasses.dataclass(slots=True, frozen=True, order=True)
    class Point:
        x: int; y: int; mag: int = dataclasses.field(init=False)
        def __post_init__(self) -> None: object.__setattr__(self, "mag", hot_poly(self.x, self.y))
    @dataclasses.dataclass(slots=True, frozen=True, order=True)
    class Point3D(Point):
        z: int = 0; tags: tuple[int, ...] = dataclasses.field(default_factory=lambda: (1, 2))
    p1, p2 = Point3D(1, 2, 3), Point3D(1, 2, 4, (7,))
    def _dc_err() -> str:
        try: p1.x = 9  # type: ignore[misc]
        except dataclasses.FrozenInstanceError as exc: return type(exc).__name__
        return "no_error"
    record("dataclasses", (p1, p2), lambda: (
        p1 < p2, p1.mag, p2.tags, hash(p1) == hash(Point3D(1, 2, 3)), _dc_err(),
    ))
    # 3. abc + enum + metaclasses + __init_subclass__
    reg: list[str] = []
    class Meta(abc.ABCMeta):
        def __new__(mcs, name: str, bases: tuple[type, ...], ns: dict[str, Any], **kw: Any) -> type:
            ns["meta_tag"] = f"M:{name}"
            return super().__new__(mcs, name, bases, ns, **kw)
    class Base(metaclass=Meta):
        def __init_subclass__(cls, weight: int = 1, **kw: Any) -> None:
            super().__init_subclass__(**kw); reg.append(f"{cls.__name__}:{weight}")
        @abc.abstractmethod
        def score(self, x: int) -> int: ...
    class Impl(Base, weight=7):
        def score(self, x: int) -> int: return hot_poly(x, 2)
    class Code(enum.IntEnum): OK = 2; ERR = 5
    class Perm(enum.Flag): R = 1; W = 2; X = 4
    def _abc_err() -> str:
        try: Base()  # type: ignore[abstract]
        except TypeError as exc: return type(exc).__name__
        return "no_error"
    impl = Impl()
    record("abc_enum_meta", (impl, reg), lambda: (
        impl.score(4), impl.meta_tag, tuple(reg), _abc_err(), int(Code.OK + Code.ERR),
        type(Code.OK + Code.ERR).__name__, (Perm.R | Perm.W).value, bool(Perm.X & (Perm.R | Perm.X)),
    ))
    # 4. Descriptors, diamond C3 MRO + super(), __class__ swap, monkey-patching
    class DataDesc:
        def __set_name__(self, owner: type, name: str) -> None: self.key = f"_{name}"
        def __get__(self, obj: Any, owner: type | None = None) -> Any:
            return self if obj is None else getattr(obj, self.key, 0) * 2
        def __set__(self, obj: Any, val: Any) -> None: setattr(obj, self.key, val + 1)
    class NonDataDesc:
        def __get__(self, obj: Any, owner: type | None = None) -> Any: return 99 if obj is None else 42
    class M0:
        def chain(self) -> list[str]: return ["M0"]
    class M1(M0):
        def chain(self) -> list[str]: return ["M1", *super().chain()]
    class M2(M0):
        def chain(self) -> list[str]: return ["M2", *super().chain()]
    class Diamond(M1, M2):
        dd, nd = DataDesc(), NonDataDesc()
        def __init__(self, v: int) -> None: self._p = v
        @property
        def p(self) -> int: return self._p
        @p.setter
        def p(self, v: int) -> None: self._p = v * 3
        @classmethod
        def cm(cls, x: int) -> str: return f"{cls.__name__}:{x}"
        @staticmethod
        def sm(x: int) -> int: return x + 10
        def chain(self) -> list[str]: return ["D", *super().chain()]
    class Alt:
        def tag(self) -> str: return "alt"
    def _run_desc() -> Any:
        d = Diamond(2); d.dd, d.p, nd0 = 5, 4, d.nd
        d.__dict__["nd"] = 77; nd1, ch0 = d.nd, d.chain()
        Diamond.sm = staticmethod(lambda x: x + 20)  # type: ignore[method-assign]
        sm1 = Diamond.sm(1)
        Diamond.sm = staticmethod(lambda x: x + 10)  # type: ignore[method-assign]
        swap = Alt(); cls0 = type(swap).__name__
        swap.__class__ = Diamond  # type: ignore[assignment]
        return (d.dd, d.p, nd0, nd1, ch0, Diamond.cm(3), sm1, cls0, isinstance(swap, Diamond), swap.cm(5))
    record("descriptors_mro", (Diamond, Alt), _run_desc)
    # 5. Duck typing & evil re-entrant dunders (subclass vs PyLong_CheckExact)
    class MyInt(int):
        def __add__(self, o: object) -> Any: return MyInt(int(self) + int(o) + 100)  # type: ignore[arg-type]
    reent: dict[str, Any] = {"hits": 0, "depth": 0, "items": [1, 2, 3]}
    class Evil:
        def __init__(self, v: int) -> None: self.v = v
        def __add__(self, o: Any) -> int:
            reent["hits"] += 1
            if reent["depth"] == 0:
                reent["depth"] += 1; reent["items"].append(hot_sum_sq(6)); reent["depth"] -= 1
            return self.v + int(o) + 1
        def __radd__(self, o: Any) -> int: return int(o) + self.v + 2
        def __index__(self) -> int: reent["items"].append(9); return 1
        def __eq__(self, o: object) -> bool: return isinstance(o, Evil) and self.v == o.v
        def __hash__(self) -> int: return self.v ^ 0x5A
        def __getattr__(self, name: str) -> Any: return f"dyn:{name}:{self.v}"
        def __getitem__(self, k: int) -> int: return reent["items"][k % len(reent["items"])] + self.v
        def __del__(self) -> None: reent["hits"] += 1
    def _run_evil() -> Any:
        reent["hits"], reent["depth"], reent["items"] = 0, 0, [1, 2, 3]
        mi, e, tmp = MyInt(5), Evil(3), Evil(4)
        idx_val = [10, 20, 30][e]
        out = (mi + 2, type(mi + 2).__name__, hot_poly(mi, 4), type(hot_poly(mi, 4)).__name__,
               e + 5, 5 + e, idx_val, e.ghost, e[0], hash(e), e == Evil(3), len(reent["items"]))
        del tmp, e; gc.collect()
        return (*out, reent["hits"])
    record("duck_evil_dunders", (reent,), _run_evil)
    # 6. Closures, *args/**kwargs, contextmanager + __exit__, try/except*/finally, stdlib
    class Suppressor:
        def __init__(self, log: list[str]) -> None: self.log = log
        def __enter__(self) -> Suppressor: return self
        def __exit__(self, exc_t: Any, exc: Any, tb: Any) -> bool:
            self.log.append(f"exit:{exc_t.__name__ if exc_t else 'none'}")
            return exc_t is RuntimeError
    @contextlib.contextmanager
    def ctx_val(log: list[str]) -> Any:
        try: yield
        except ValueError: log.append("suppressed")
        finally: log.append("fin")
    def _run_closures_stdlib() -> Any:
        cell = 10
        def acc(*args: int, **kw: int) -> int:
            nonlocal cell; cell += sum(args) + kw.get("bonus", 0); return cell
        log: list[str] = []
        with ctx_val(log): raise ValueError("boom")
        with Suppressor(log): raise RuntimeError("sup")
        eg: list[str] = []
        try: raise ExceptionGroup("eg", [KeyError("k"), ZeroDivisionError("z")])
        except* KeyError: eg.append("KeyError")
        except* ZeroDivisionError: eg.append("ZeroDivisionError")
        finally: eg.append("finally")
        fr = fractions.Fraction(3, 4) + fractions.Fraction(1, 6)
        dec = decimal.Decimal("0.1") + decimal.Decimal("0.2")
        vals = [3, 1, 4, 1, 5, 9]; heap = list(vals); heapq.heapify(heap)
        popped, svals = [heapq.heappop(heap), heapq.heappop(heap)], sorted(vals)
        od = collections.OrderedDict([("b", 2), ("a", 1)]); od.move_to_end("b")
        dq = collections.deque([1, 2, 3], maxlen=3); dq.append(4)
        rt = json.loads(json.dumps({"k": [1, -0.0, True, "s"], "n": None}, sort_keys=True))
        return (acc(1, 2, bonus=3), acc(4), log, eg, fr, dec, statistics.mean(vals),
                statistics.median(vals), statistics.fmean(vals), popped,
                bisect.bisect_left(svals, 4), list(od.items()), list(dq), rt)
    record("closures_containers_exc", (), _run_closures_stdlib)
    # 7. Real unedited stdlib targets: _pydecimal, difflib, fractions, ipaddress, tomllib.
    def _run_pydecimal() -> Any:
        d1 = _pydecimal.Decimal("12.345")
        d2 = _pydecimal.Decimal("0.655")
        with _pydecimal.localcontext() as ctx:
            ctx.prec = 10
            s, q = d1 + d2, (d1 * _pydecimal.Decimal("3")).quantize(_pydecimal.Decimal("0.01"))
        return (str(s), str(q), s == _pydecimal.Decimal("13.000"))

    def _run_difflib() -> Any:
        sm = difflib.SequenceMatcher(None, "alpha_beta_gamma_123", "alpha_delta_gamma_123")
        ud = list(difflib.unified_diff(["a\n", "b\n", "c\n"], ["a\n", "x\n", "c\n"], lineterm=""))
        return (round(sm.ratio(), 6), len(sm.get_matching_blocks()), ud)

    def _run_fractions() -> Any:
        f1 = fractions.Fraction(355, 113)
        f2 = fractions.Fraction(22, 7)
        return (f1 - f2, f1.limit_denominator(20), f2 > f1)

    def _run_ipaddress() -> Any:
        net = ipaddress.ip_network("192.168.10.0/24")
        sub = ipaddress.ip_network("192.168.10.64/26")
        addr = ipaddress.IPv4Address("192.168.10.77")
        summarized = [str(n) for n in ipaddress.summarize_address_range(
            ipaddress.IPv4Address("10.0.0.0"), ipaddress.IPv4Address("10.0.0.3")
        )]
        return (sub.subnet_of(net), addr in sub, net.num_addresses, summarized)

    toml_doc = (
        "[server]\nhost = '127.0.0.1'\nports = [8000, 8001, 8002]\nenabled = true\n"
        "ratio = 0.75\n[[items]]\nname = 'a'\nval = 1\n[[items]]\nname = 'b'\nval = 2\n"
    )

    def _run_tomllib() -> Any:
        return tomllib.loads(toml_doc)

    record("stdlib_pydecimal", (), _run_pydecimal)
    record("stdlib_difflib", (), _run_difflib)
    record("stdlib_fractions", (), _run_fractions)
    record("stdlib_ipaddress", (), _run_ipaddress)
    record("stdlib_tomllib", (), _run_tomllib)
    # Diagnostic-only baseline (NOT counted as native witnesses in `_clean_native_kernels()`):
    # records whether real unedited stdlib functions compile yet without weakening witness gates.
    stdlib_diagnostics: list[tuple[str, Any]] = [
        ("_pydecimal.Decimal.__add__", _pydecimal.Decimal.__add__),
        ("difflib.SequenceMatcher.ratio", difflib.SequenceMatcher.ratio),
        ("fractions.Fraction.limit_denominator", fractions.Fraction.limit_denominator),
        ("ipaddress.IPv4Address._ip_int_from_string", ipaddress.IPv4Address._ip_int_from_string.__func__),
        ("tomllib._parser.parse_array", tomllib._parser.parse_array),
    ]
    meta: dict[str, Any] = {"v16_enabled": True, "kernels": {}, "stdlib_diagnostics": {}, "stats": {}}
    if v16_mod is not None:
        meta["v16_enabled"] = bool(v16_mod.is_enabled())
        meta["kernels"] = {n: {k: v16_mod.inspect(f).get(k) for k in ("compiled", "native_ok_returns", "stock_fallbacks", "deopt_exits")} for n, f in hot_fns}
        meta["stdlib_diagnostics"] = {
            n: {k: v16_mod.inspect(f).get(k) for k in ("compiled", "native_ok_returns", "stock_fallbacks", "deopt_exits")}
            for n, f in stdlib_diagnostics
        }
        st = v16_mod.stats()
        meta["stats"] = {k: st.get(k) for k in ("compiled_functions", "native_calls", "bailout_calls", "watcher_invalidations")}
    return {"scenarios": scenarios, "leaks": leaks_all, "meta": meta}
def _resolve_lib_dir(raw: str) -> Path:
    p = Path(raw).resolve()
    for cand in (p.parent if p.name == "test" else None, p, p / "Lib"):
        if cand is not None and (cand / "test" / "test_decorators.py").is_file(): return cand
    raise FileNotFoundError(f"Cannot locate CPython Lib/test directory under {raw}")

def _run_libtest_worker(mod_name: str, lib_dir: str, out_path: str, use_jit: bool) -> int:
    sys.path.insert(0, lib_dir)
    v16_mod = None
    if use_jit:
        import v16 as v16_mod  # noqa: PLC0415 - keep baseline stock subprocess free of v16 import side effects
        v16_mod.enable(warmup=1)
    tests: dict[str, str] = {}
    class _Rec(unittest.TestResult):
        def addSuccess(self, t: Any) -> None: super().addSuccess(t); tests[t.id()] = "pass"
        def addFailure(self, t: Any, e: Any) -> None: super().addFailure(t, e); tests[t.id()] = "fail"
        def addError(self, t: Any, e: Any) -> None: super().addError(t, e); tests[t.id()] = "error"
        def addSkip(self, t: Any, r: str) -> None: super().addSkip(t, r); tests[t.id()] = "skip"
        def addExpectedFailure(self, t: Any, e: Any) -> None: super().addExpectedFailure(t, e); tests[t.id()] = "xfail"
        def addUnexpectedSuccess(self, t: Any) -> None: super().addUnexpectedSuccess(t); tests[t.id()] = "xpass"
    t0 = time.monotonic()
    unittest.defaultTestLoader.loadTestsFromName(f"test.{mod_name}").run(_Rec())
    stats = {k: v16_mod.stats().get(k) for k in ("compiled_functions", "native_calls", "bailout_calls", "watcher_invalidations")} if v16_mod else {}
    Path(out_path).write_text(json.dumps({"tests": tests, "elapsed_s": round(time.monotonic() - t0, 3), "v16_enabled": bool(v16_mod.is_enabled()) if v16_mod else True, "stats": stats}), encoding="utf-8")
    return 0

def _spawn_json(cmd: list[str], out_path: str | None, timeout: int) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, env={**os.environ, "V16": "0"}, capture_output=True, text=True, timeout=timeout)
        raw = Path(out_path).read_text(encoding="utf-8") if out_path and p.returncode == 0 and Path(out_path).stat().st_size else p.stdout
        return {"rc": p.returncode, "timed_out": False, "elapsed_s": round(time.monotonic() - t0, 3), "data": json.loads(raw) if p.returncode == 0 and raw.strip() else {}, "stderr": p.stderr[-1200:]}
    except subprocess.TimeoutExpired:
        return {"rc": -999, "timed_out": True, "elapsed_s": float(timeout), "data": {}, "stderr": f"timeout>{timeout}s"}

def _clean_native_kernels(kernels: dict[str, Any]) -> list[str]:
    def _is_int_eq(val: Any, target: int) -> bool:
        return type(val) is int and val == target

    return [
        k for k, v in kernels.items()
        if v.get("compiled") is True
        and type(v.get("native_ok_returns")) is int
        and v["native_ok_returns"] > 0
        and _is_int_eq(v.get("stock_fallbacks"), 0)
        and _is_int_eq(v.get("deopt_exits"), 0)
    ]

def run_mode1() -> dict[str, Any]:
    sr, jr = _spawn_json([sys.executable, __file__, "--_worker", "stock"], None, 60), _spawn_json([sys.executable, __file__, "--_worker", "jit"], None, 60)
    if sr["rc"] or jr["rc"]:
        return {"ok": False, "error": f"worker failed stock_rc={sr['rc']} jit_rc={jr['rc']}: {sr['stderr'] or jr['stderr']}", "scenarios": {}, "kernels": {}}
    stock, jit, meta = sr["data"], jr["data"], jr["data"]["meta"]
    results = {n: ("pass" if jit["scenarios"].get(n) == exp else "fail") for n, exp in stock["scenarios"].items()}
    failures = [f"{n}: mismatch\n  exp={stock['scenarios'][n]}\n  got={jit['scenarios'].get(n)}" for n, st in results.items() if st == "fail"]
    if jit["leaks"] and not stock["leaks"]: failures.append(f"refcount drift under v16: {jit['leaks']}")
    if not meta.get("v16_enabled"): failures.append("v16.is_enabled() became False during Mode 1")
    compiled = _clean_native_kernels(meta.get("kernels", {}))
    if not compiled: failures.append(f"No clean native witness (compiled, native_ok_returns>0, stock_fallbacks==0, deopt_exits==0): {meta.get('kernels')}")
    stats = meta.get("stats", {})
    if int(stats.get("native_calls", 0)) <= 0:
        failures.append(f"Mode 1 native_calls floor violated: {stats}")
    return {"ok": not failures, "scenarios": results, "failures": failures, "kernels": meta.get("kernels", {}),
            "stdlib_diagnostics": meta.get("stdlib_diagnostics", {}),
            "compiled_kernels": compiled, "stats": stats, "v16_enabled": meta.get("v16_enabled", False)}

def run_mode2(raw_path: str, modules: list[str], timeout: int) -> dict[str, Any]:
    lib_dir, rows, any_fail = _resolve_lib_dir(raw_path), [], False
    cnt = lambda d: {k: sum(1 for v in d.values() if v == k) for k in ("pass", "fail", "error", "skip")}
    for mod in modules:
        pair: dict[str, dict[str, Any]] = {}
        for mode in ("stock", "jit"):
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf: out_path = tf.name
            try: pair[mode] = _spawn_json([sys.executable, __file__, "--_libtest-worker", mod, str(lib_dir), out_path, mode], out_path, timeout)
            finally:
                with contextlib.suppress(OSError): os.unlink(out_path)
        stock, jit = pair["stock"], pair["jit"]
        st_t, jt_t = stock["data"].get("tests", {}), jit["data"].get("tests", {})
        base_pass = sorted(tid for tid, st in st_t.items() if st == "pass")
        regs = [{"id": tid, "jit": jt_t.get(tid, "missing")} for tid in base_pass if jt_t.get(tid) != "pass"]
        jit_ok = bool(jit["data"].get("v16_enabled", False))
        jit_stats = jit["data"].get("stats", {})
        native_floor_ok = not base_pass or (
            int(jit_stats.get("compiled_functions", 0)) > 0 and int(jit_stats.get("native_calls", 0)) > 0
        )
        stock_bad = stock["rc"] != 0 or stock["timed_out"] or not base_pass
        failed = stock_bad or jit["rc"] != 0 or jit["timed_out"] or bool(regs) or not jit_ok or not native_floor_ok
        any_fail |= failed
        status = "no_baseline" if stock_bad else ("fail" if failed else "pass")
        rows.append({"module": mod, "status": status,
                     "stock_rc": stock["rc"], "jit_rc": jit["rc"], "timed_out": jit["timed_out"], "stock": cnt(st_t), "jit": cnt(jt_t),
                     "baseline_pass": len(base_pass), "regressions": regs[:20], "regression_count": len(regs),
                     "stock_s": stock["elapsed_s"], "jit_s": jit["elapsed_s"], "v16_enabled": jit_ok,
                     "native_floor_ok": native_floor_ok,
                     "stats": jit_stats, "stderr_tail": jit["stderr"] if jit["rc"] else ""})
    return {"ok": not any_fail, "lib_dir": str(lib_dir), "modules": rows}

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="V16 Layer B Stdlib & CPython Lib/test Differential Harness")
    ap.add_argument("--cpython-lib-test", default=os.environ.get("V16_CPYTHON_LIB_TEST", ""))
    ap.add_argument("--modules", default=""); ap.add_argument("--list-modules", action="store_true")
    ap.add_argument("--json-out", default=""); ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--_worker", choices=("stock", "jit"), default="")
    ap.add_argument("--_libtest-worker", nargs=4, metavar=("MOD", "LIBDIR", "OUT", "MODE"))
    args = ap.parse_args(argv)
    if args._worker: print(json.dumps(_run_scenarios(args._worker == "jit"))); return 0
    if args._libtest_worker: return _run_libtest_worker(*args._libtest_worker[:3], args._libtest_worker[3] == "jit")
    if args.list_modules: print("\n".join(CURATED_MODULES)); return 0
    modules = [m.strip() for m in args.modules.split(",") if m.strip()] if args.modules else list(CURATED_MODULES)
    for m in modules:
        if not _MOD_RE.match(m): ap.error(f"Invalid module name: {m!r}")
    m1 = run_mode1()
    print(f"[mode1] ok={m1['ok']} v16_enabled={m1.get('v16_enabled')} compiled_kernels={m1.get('compiled_kernels')} stats={m1.get('stats')}")
    diag = m1.get("stdlib_diagnostics") or {}
    if diag:
        diag_nat = sum(1 for v in diag.values() if v.get("compiled") is True and int(v.get("native_ok_returns", 0)) > 0)
        print(f"  stdlib_diagnostics (non-witness): compiled={diag_nat}/{len(diag)}")
    if m1.get("error"): print(f"  ERROR: {m1['error']}", file=sys.stderr)
    for name, st in m1.get("scenarios", {}).items(): print(f"  scenario {name:24s} {st}")
    for msg in m1.get("failures", []): print(f"  FAIL: {msg}", file=sys.stderr)
    report: dict[str, Any] = {"python": sys.version, "mode1": m1, "mode2": None}
    ok = bool(m1["ok"])
    if args.cpython_lib_test:
        m2 = run_mode2(args.cpython_lib_test, modules, args.timeout)
        report["mode2"], ok = m2, ok and bool(m2["ok"])
        print(f"[mode2] ok={m2['ok']} lib_dir={m2['lib_dir']}")
        for r in m2["modules"]:
            print(f"  {r['module']:18s} {r['status']:11s} base={r['baseline_pass']:3d} reg={r['regression_count']:2d} jit_rc={r['jit_rc']:3d} stock={r['stock_s']:.2f}s jit={r['jit_s']:.2f}s")
            for reg in r["regressions"][:5]: print(f"    REGR: {reg['id']} -> {reg['jit']}", file=sys.stderr)
    if args.json_out: Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
