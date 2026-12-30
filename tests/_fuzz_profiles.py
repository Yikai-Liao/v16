# SPDX-License-Identifier: MIT
"""Dynamic (Profile 2) and Container (Profile 3) AST generators for tests/test_diff_fuzzer.py."""

from __future__ import annotations

import ast, random
from typing import Any

_INTS = (-11, -7, -3, -2, -1, 0, 1, 2, 3, 5, 7, 13, 31)
_BOUNDARY = (0, -1, 1, 2, -2, True, False, (1 << 53) + 1, (1 << 62) - 1, -(1 << 63))
_WORDS = ("alpha", "beta", "gamma", "delta", "v16", "py")
_CaseT = tuple[ast.FunctionDef, list[tuple[str, tuple[Any, ...]]], str | None, str, list[ast.stmt]]


def _parse_case(src: str, calls: list[tuple[str, tuple[Any, ...]]], profile: str) -> _CaseT:
    mod = ast.parse(src)
    entry = mod.body[-1]
    assert isinstance(entry, ast.FunctionDef) and entry.name == "f_entry"
    return entry, calls, None, profile, mod.body[:-1]


def _gen_dyn_decorators(rng: random.Random) -> _CaseT:
    k1, k2 = rng.choice((-5, -2, 1, 2, 3, 5, 7)), rng.choice((-7, -3, 2, 4, 6, 9))
    scale, bias = rng.choice((1, 2, 3, -2)), rng.choice((-3, -1, 0, 2, 4))
    d2 = "@_deco2\n" if rng.random() < 0.65 else ""
    cache = "@functools.lru_cache(maxsize=8)\n" if rng.random() < 0.45 else ""
    use_set = rng.random() < 0.55
    lim = rng.choice((500, 900, 1700, 3100))
    setter = (
        f"    @val.setter\n    def val(self, nv):\n"
        f"        if isinstance(nv, int) and abs(nv) > {lim}: raise ValueError('range')\n"
        f"        self._v = nv\n"
        if use_set else ""
    )
    assign_p = f"    obj.val = obj.val + {bias}\n" if use_set else ""
    src = f"""
def _deco1(fn):
    @functools.wraps(fn)
    def _wrap(*args, **kwargs):
        res = fn(*args, **kwargs)
        return res + {bias} if type(res) is int else res
    return _wrap

def _deco2(fn):
    @functools.wraps(fn)
    def _wrap(x, y=0): return fn(x * {scale}, y)
    return _wrap

{cache}def _hot(a, b={k1}):
    acc = a
    for i in range(4): acc = (acc + b + i) if (i & 1) == 0 else (acc ^ (b - i))
    return acc

class _Box:
    def __init__(self, v): self._v = v
    @property
    def val(self): return self._v + {k1}
{setter}    @classmethod
    def make(cls, v): return cls(v)
    @staticmethod
    def mix(a, b): return a * {scale} - b

@_deco1
{d2}def _target(x, y={k1}): return _hot(x, y)

def _mutate():
    _hot.__defaults__ = ({k2},)

def f_entry(a, b):
    obj = _Box.make(a)
{assign_p}    try:
        r1, r2 = _target(a, b), _target(obj.val)
        r3 = _Box.mix(r1, r2)
    except ValueError:
        return ('err', a)
    return (r1, r2, r3, _hot(a))
"""
    calls = [
        ("primary", (rng.choice(_INTS), rng.choice(_INTS))),
        ("mutate", (rng.choice(_BOUNDARY), rng.choice(_INTS))),
        ("nasty", (rng.choice(_INTS), rng.choice((True, False, 0, -1)))),
    ]
    return _parse_case(src, calls, "dynamic")


def _gen_dyn_mro_patch(rng: random.Random) -> _CaseT:
    diamond = rng.random() < 0.65
    patch = rng.choice(("method", "attr", "swap"))
    slotted = rng.random() < 0.45 and patch != "swap"
    k1, k2, bias = rng.choice((-4, -1, 1, 2, 3, 5)), rng.choice((-6, -2, 2, 4, 7)), rng.choice((1, 2, 3, -3))
    s_b = "    __slots__ = ('_d', '_n')\n" if slotted else ""
    s_e = "    __slots__ = ()\n" if slotted else ""
    if diamond:
        hier = f"""
class _Left(_Base):
{s_e}    def step(self, x): return super().step(x) * 2 + {bias}
class _Right(_Base):
{s_e}    def step(self, x): return super().step(x) - {k1}
class _Child(_Left, _Right):
{s_e}    def step(self, x): return super().step(x) + self.d
"""
    else:
        hier = f"""
class _Mid(_Base):
{s_e}    def step(self, x): return super().step(x) + {bias}
class _Child(_Mid):
{s_e}    def step(self, x): return super().step(x) + self.d
"""
    mut = {
        "method": f"    _Base.step = lambda self, x: x - self.scale + {k2}\n",
        "attr": f"    _Base.scale = {k2}\n",
        "swap": "    _FLAG[0] = True\n",
    }[patch]
    swap = "    if _FLAG[0]: obj.__class__ = _Alt\n" if patch == "swap" else ""
    shadow = "" if slotted else "    obj.__dict__['nd'] = a + 7\n"
    src = f"""
_FLAG = [False]
class _DataDesc:
    def __get__(self, obj, owner=None): return 0 if obj is None else obj._d
    def __set__(self, obj, val): obj._d = val + {bias}
class _NonDataDesc:
    def __get__(self, obj, owner=None): return -1 if obj is None else obj._n + {k1}
class _Base:
{s_b}    scale = {k1}
    d, nd = _DataDesc(), _NonDataDesc()
    def __init__(self, x): self._d, self._n = x, x + {bias}
    def step(self, x): return x + self.scale
{hier}class _Alt(_Base):
{s_b}    def step(self, x): return x * {k2} - self.scale
def _hot(x, y):
    acc = x
    for i in range(3): acc = acc + y - i
    return acc
def _mutate():
{mut}
def f_entry(a, b):
    obj = _Child(a)
    obj.d = b
    nd0 = obj.nd
{shadow}{swap}    nd1 = obj.nd
    return (obj.step(_hot(a, b)), obj.d, nd0, nd1, type(obj).__name__)
"""
    calls = [
        ("primary", (rng.choice(_INTS), rng.choice(_INTS))),
        ("mutate", (rng.choice(_INTS), rng.choice(_BOUNDARY[:7]))),
        ("nasty", (rng.choice(_INTS), rng.choice((True, False, -1, 0)))),
    ]
    return _parse_case(src, calls, "dynamic")


def _gen_dyn_evil_dunders(rng: random.Random) -> _CaseT:
    k_trig = rng.choice((2, 3, 4))
    effect = rng.choice(("global", "container", "swap", "raise", "reenter"))
    bias = rng.choice((-3, -1, 1, 2, 5))
    mode = rng.choice(("add", "index", "bool", "cmp", "attr_item"))
    eff_src = {
        "global": f"            G_STATE[0] += {bias}\n",
        "container": "            G_BUF.append(self.v)\n            if len(G_BUF) > 6: del G_BUF[0]\n",
        "swap": "            self.__class__ = _AltDuck\n",
        "raise": "            raise _FuzzBoom('k')\n",
        "reenter": (
            "            if G_DEPTH[0] < 2:\n"
            "                G_DEPTH[0] += 1\n"
            "                try: self.v += _hot(self.v, 1)\n"
            "                finally: G_DEPTH[0] -= 1\n"
        ),
    }[effect]
    op_src = {
        "add": "        r = d + b + (b + d)\n",
        "index": "        r = [10, 20, 30, 40][d.__index__() & 3]\n",
        "bool": "        r = (a if d else b) + (1 if d == mi else 0)\n",
        "cmp": "        r = (1 if d < mi else 2) + (4 if d == a else 0)\n",
        "attr_item": "        r = d.missing_attr + d[a]\n",
    }[mode]
    mi_line = "mi = _MyInt(a)" if rng.random() < 0.75 else "mi = a"
    src = f"""
G_STATE, G_BUF, G_DEPTH = [0], [1, 2], [0]
class _FuzzBoom(Exception): pass
class _MyInt(int):
    def __add__(self, o): return int(self) + int(o) + {bias}
    def __radd__(self, o): return int(o) + int(self) - {bias}
    def __bool__(self): return (int(self) & 1) == 0
class _AltDuck:
    def __init__(self, v): self.v, self.n = v, 0
    def __add__(self, o): return self.v - (int(o) if isinstance(o, int) else 1)
    def __radd__(self, o): return self.__add__(o)
    def __index__(self): return abs(int(self.v)) % 4
    def __bool__(self): return False
    def __eq__(self, o): return False
    def __lt__(self, o): return True
    def __getattr__(self, name): return self.v + 9
    def __getitem__(self, key): return self.v - (key if isinstance(key, int) else 0)
class _EvilDuck:
    def __init__(self, v): self.v, self.n = v, 0
    def _tick(self):
        self.n += 1
        if self.n == {k_trig}:
{eff_src}    def __add__(self, o): self._tick(); return self.v + (int(o) if isinstance(o, int) else 0) + {bias}
    def __radd__(self, o): self._tick(); return (int(o) if isinstance(o, int) else 0) - self.v
    def __index__(self): self._tick(); return abs(int(self.v)) % 4
    def __bool__(self): self._tick(); return (self.v + self.n) != 0
    def __eq__(self, o): self._tick(); return self.v == (int(o) if isinstance(o, int) else o)
    def __lt__(self, o): self._tick(); return self.v < (int(o) if isinstance(o, int) else 0)
    def __getattr__(self, name): self._tick(); return self.v + len(name)
    def __getitem__(self, key): self._tick(); return self.v + (key if isinstance(key, int) else 0)
def _hot(x, y):
    acc = x
    for i in range(4): acc = acc + y if (i & 1) else acc - y
    return acc
def f_entry(a, b):
    {mi_line}
    d = _EvilDuck(a)
    try:
{op_src}        t = _hot(mi, b) if isinstance(mi, int) else 0
    except _FuzzBoom:
        return ('boom', G_STATE[0], len(G_BUF), type(d).__name__)
    return (r, t, G_STATE[0], tuple(G_BUF), type(d).__name__, type(mi) is _MyInt)
"""
    calls = [("primary", (rng.choice(_INTS), rng.choice(_INTS))), ("nasty", (rng.choice(_BOUNDARY[:7]), rng.choice(_INTS)))]
    return _parse_case(src, calls, "dynamic")


def _gen_ctr_seq_map(rng: random.Random) -> _CaseT:
    step, lo, hi = rng.choice((-2, -1, 1, 2)), rng.choice((-4, -2, 0, 1)), rng.choice((1, 3, 5, 8))
    tag, pop_lim = rng.choice(_WORDS), rng.choice((1, 2, 3))
    src = f"""
def f_entry(a, b, c):
    xs = [a, b, c, a + b, b - c]
    alias = xs
    alias.append(a ^ b)
    alias[0] = b + 1
    sl = xs[{lo}:{hi}:{step}]
    bs = bytes((x & 255) for x in (a, b, c, alias[-1]))
    s = '{tag}_' + str(a) + '_' + str(b)
    d = {{'k0': a, 'k1': b, 'k2': c}}
    for k in list(d): d[k + '_x'] = d[k] * 2
    idx_err = 0
    try: _ = xs[len(xs) + 3]
    except IndexError: idx_err = 1
    try: _ = d['missing']
    except KeyError: idx_err += 2
    j, acc = 0, 0
    while xs and j < {pop_lim}:
        acc += xs.pop(0 if (j & 1) else -1)
        j += 1
    eq = ([xs, [a, b]] == [list(xs), [a, b]]) and (alias is xs)
    return (tuple(sl), tuple(xs), bs[-2:], s[::-1], tuple(sorted(d.items())), idx_err, acc, eq)
"""
    calls = [
        ("primary", (rng.choice(_INTS), rng.choice(_INTS), rng.choice(_INTS))),
        ("nasty", (rng.choice(_BOUNDARY[:7]), rng.choice(_INTS), rng.choice((True, False, -1)))),
    ]
    return _parse_case(src, calls, "container")


def _gen_ctr_closure_kwargs(rng: random.Random) -> _CaseT:
    delta, n_iter, raise_on = rng.choice((-3, -1, 1, 2, 4)), rng.choice((2, 3, 4)), rng.choice((0, 2, 99))
    src = f"""
def _tgt(x, y=1, *rest, scale=2, **kw): return x * scale + y + sum(rest) + sum(kw.values())
def _fwd(*args, **kwargs): return _tgt(*args, **kwargs)
def f_entry(a, b, c):
    cell, log = a, []
    def _step(v):
        nonlocal cell
        cell += v + {delta}
        if len(log) == {raise_on}: raise RuntimeError('cell')
        log.append(cell)
        return cell
    out, errs = 0, 0
    for i in range({n_iter}):
        try: out += _step(b if (i & 1) else c)
        except RuntimeError: errs += 1
    packed = [*[a, b], c, *log[:2]]
    merged = {{**{{'k1': a, 'scale': 3}}, **{{'k2': b, 'k1': c}}}}
    return (cell, out, errs, tuple(log), _fwd(*packed[:3], **merged))
"""
    calls = [
        ("primary", (rng.choice(_INTS), rng.choice(_INTS), rng.choice(_INTS))),
        ("nasty", (rng.choice(_BOUNDARY[:7]), rng.choice((True, False, -2)), rng.choice(_INTS))),
    ]
    return _parse_case(src, calls, "container")


def _gen_ctr_try_with(rng: random.Random) -> _CaseT:
    suppress, fin_ret, mode = rng.choice((True, False)), rng.random() < 0.35, rng.choice(("ok", "zero", "val"))
    fin = "        return ('fin', state, exc_tag)\n" if fin_ret else "        state += 10\n"
    raise_s = {"ok": "            res = a + b\n", "zero": "            res = a // (b - b)\n", "val": "            raise ValueError('boom')\n"}[mode]
    src = f"""
class _CM:
    def __init__(self, log, suppress): self.log, self.suppress = log, suppress
    def __enter__(self): self.log.append('enter'); return self
    def __exit__(self, tp, exc, tb): self.log.append(tp.__name__ if tp else 'none'); return self.suppress
def f_entry(a, b):
    log, state, exc_tag, res = [], 0, 'none', -1
    try:
        with _CM(log, {suppress}):
            state += 1
{raise_s}    except (ZeroDivisionError, ValueError) as exc:
        exc_tag, state = type(exc).__name__, state + 2
    else:
        state += 4
    finally:
{fin}    return (res, state, exc_tag, tuple(log))
"""
    calls = [("primary", (rng.choice(_INTS), rng.choice(_INTS))), ("nasty", (rng.choice(_BOUNDARY[:7]), rng.choice((0, -1, True, False))))]
    return _parse_case(src, calls, "container")


def generate_dynamic_case(case_seed: int) -> _CaseT:
    rng = random.Random(case_seed)
    return rng.choice((_gen_dyn_decorators, _gen_dyn_mro_patch, _gen_dyn_evil_dunders))(rng)


def generate_container_case(case_seed: int) -> _CaseT:
    rng = random.Random(case_seed)
    return rng.choice((_gen_ctr_seq_map, _gen_ctr_closure_kwargs, _gen_ctr_try_with))(rng)
