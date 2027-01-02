# SPDX-License-Identifier: MIT
"""Canonical differential-oracle comparison helpers shared by `v16.verify` and fuzzers.

Interface contract:
  - Enforces exact runtime type (`bool` vs `int` vs `float`, subclass vs builtin), IEEE-754
    sign/NaN semantics (`-0.0 != 0.0`, `NaN == NaN`), dict insertion order and exact key/value
    types, exception `(module, qualname, args, tb_lineno)` parity (optionally requiring class
    identity), and non-retaining traceback extraction so caller refcounts remain exact.
  - Pure Python stdlib; safe to import without initializing the native JIT engine.
"""

from __future__ import annotations

import math
import struct
import sys
from typing import Any, Callable


def _float_bits(x: float) -> str:
    return "nan" if math.isnan(x) else struct.pack("!d", x).hex()


def _has_base(ty: type, base: type) -> bool:
    return any(cls is base for cls in type.__dict__["__mro__"].__get__(ty))


def _rollback_seen(seen: dict[tuple[int, int], None], mark: int) -> None:
    while len(seen) > mark:
        seen.popitem()


def _all_exact_hashable(items: Any) -> bool:
    for x in items:
        tx = type(x)
        if tx is not int and tx is not str and tx is not bytes:
            return False
    return True


def values_equal(
    exp: Any,
    got: Any,
    _seen: dict[tuple[int, int], None] | None = None,
    _exp_arg_ids: dict[int, int] | None = None,
    _got_arg_ids: dict[int, int] | None = None,
) -> bool:
    """Compare two Python values strictly by exact type, float bits, and container structure."""
    if _exp_arg_ids is not None or _got_arg_ids is not None:
        e_slot = _exp_arg_ids.get(id(exp)) if _exp_arg_ids is not None else None
        g_slot = _got_arg_ids.get(id(got)) if _got_arg_ids is not None else None
        if e_slot != g_slot:
            return False
    exp_ty = type(exp)
    if exp_ty is not type(got):
        return False
    if _has_base(exp_ty, float):
        return (math.isnan(exp) and math.isnan(got)) or (
            struct.pack("!d", exp) == struct.pack("!d", got)
        )
    if _has_base(exp_ty, complex):
        er, ei = complex.__getnewargs__(exp)
        gr, gi = complex.__getnewargs__(got)
        return values_equal(er, gr) and values_equal(ei, gi)
    if _has_base(exp_ty, int):
        return int.__eq__(exp, got) is True
    if _has_base(exp_ty, str):
        return str.__eq__(exp, got) is True
    if _has_base(exp_ty, bytes):
        return bytes.__eq__(exp, got) is True
    if _has_base(exp_ty, bytearray):
        return bytearray.__eq__(exp, got) is True
    if _has_base(exp_ty, tuple) or _has_base(exp_ty, list):
        is_tup = _has_base(exp_ty, tuple)
        seq_len = tuple.__len__ if is_tup else list.__len__
        seq_iter = tuple.__iter__ if is_tup else list.__iter__
        if seq_len(exp) != seq_len(got):
            return False
        seen = {} if _seen is None else _seen
        pair = (id(exp), id(got))
        if pair in seen:
            return True
        seen[pair] = None
        return all(
            values_equal(a, b, seen, _exp_arg_ids, _got_arg_ids)
            for a, b in zip(seq_iter(exp), seq_iter(got))
        )
    if _has_base(exp_ty, dict):
        ei = tuple(dict.items(exp))
        gi = tuple(dict.items(got))
        if len(ei) != len(gi):
            return False
        seen = {} if _seen is None else _seen
        pair = (id(exp), id(got))
        if pair in seen:
            return True
        seen[pair] = None
        return all(
            values_equal(ek, gk, seen, _exp_arg_ids, _got_arg_ids)
            and values_equal(ev, gv, seen, _exp_arg_ids, _got_arg_ids)
            for (ek, ev), (gk, gv) in zip(ei, gi)
        )
    if _has_base(exp_ty, set) or _has_base(exp_ty, frozenset):
        is_set = _has_base(exp_ty, set)
        s_len = set.__len__ if is_set else frozenset.__len__
        s_iter = set.__iter__ if is_set else frozenset.__iter__
        if s_len(exp) != s_len(got):
            return False
        if (exp_ty is set or exp_ty is frozenset) and _all_exact_hashable(s_iter(exp)) and _all_exact_hashable(s_iter(got)):
            return (set.__eq__ if is_set else frozenset.__eq__)(exp, got)
        e_items = tuple(s_iter(exp))
        g_items = tuple(s_iter(got))
        if _all_exact_hashable(e_items) and _all_exact_hashable(g_items):
            return set(e_items) == set(g_items)
        seen = {} if _seen is None else _seen
        pair = (id(exp), id(got))
        if pair in seen:
            return True
        outer_mark = len(seen)
        seen[pair] = None
        unmatched = list(g_items)
        for item in e_items:
            hit: int | None = None
            for i, cand in enumerate(unmatched):
                trial_mark = len(seen)
                if values_equal(item, cand, seen, _exp_arg_ids, _got_arg_ids):
                    hit = i
                    break
                _rollback_seen(seen, trial_mark)
            if hit is None:
                _rollback_seen(seen, outer_mark)
                return False
            unmatched.pop(hit)
        return True
    return bool(exp == got)


def fmt_val(v: Any, _seen: set[int] | None = None) -> str:
    """Format a value with its exact type (and IEEE-754 hex bits for floats)."""
    vt = type(v)
    tname = vt.__name__
    if _has_base(vt, float):
        return f"{v!r}<{tname}:{_float_bits(v)}>"
    if _has_base(vt, tuple):
        seen = set() if _seen is None else _seen
        vid = id(v)
        if vid in seen:
            return f"<cycle:{tname}>"
        seen.add(vid)
        try:
            inner = ", ".join(fmt_val(x, seen) for x in tuple.__iter__(v)) + (
                "," if tuple.__len__(v) == 1 else ""
            )
            return f"({inner})" if vt is tuple else f"{tname}({inner})"
        finally:
            seen.discard(vid)
    if _has_base(vt, list):
        seen = set() if _seen is None else _seen
        vid = id(v)
        if vid in seen:
            return f"<cycle:{tname}>"
        seen.add(vid)
        try:
            inner = ", ".join(fmt_val(x, seen) for x in list.__iter__(v))
            return f"[{inner}]<{tname}>"
        finally:
            seen.discard(vid)
    if _has_base(vt, dict):
        seen = set() if _seen is None else _seen
        vid = id(v)
        if vid in seen:
            return f"<cycle:{tname}>"
        seen.add(vid)
        try:
            inner = ", ".join(f"{fmt_val(k, seen)}: {fmt_val(val, seen)}" for k, val in dict.items(v))
            return f"{{{inner}}}<{tname}>"
        finally:
            seen.discard(vid)
    if _has_base(vt, set) or _has_base(vt, frozenset):
        seen = set() if _seen is None else _seen
        vid = id(v)
        if vid in seen:
            return f"<cycle:{tname}>"
        seen.add(vid)
        try:
            s_iter = set.__iter__ if _has_base(vt, set) else frozenset.__iter__
            parts = sorted(fmt_val(x, seen) for x in s_iter(v))
            return "{" + ", ".join(parts) + f"}}<{tname}>"
        finally:
            seen.discard(vid)
    return f"{v!r}<{tname}>"


def capture_obs(fn: Callable[..., Any], args: list[Any] | tuple[Any, ...]) -> tuple[str, Any]:
    """Invoke `fn(*args)` and return `('val', res)` or `('exc', cls, args, tb_lineno)`."""
    try:
        return ("val", fn(*args))
    except BaseException as exc:
        tb = exc.__traceback__
        try:
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next
            tb_line = tb.tb_lineno if tb is not None else None
            return ("exc", type(exc), exc.args, tb_line)
        finally:
            # Break the frame <-> traceback cycle immediately so args/fn never linger for GC.
            del tb


def fmt_obs(entry: tuple[Any, ...]) -> str:
    """Format a captured call observation for mismatch diagnostics."""
    if entry[0] == "val":
        return fmt_val(entry[1])
    cls = entry[1]
    args = entry[2] if len(entry) > 2 else ()
    line = entry[3] if len(entry) > 3 else None
    suffix = f"@L{line}" if line is not None else ""
    return f"EXC({cls.__module__}.{cls.__qualname__}{fmt_val(args)}{suffix})"


def diff_obs(
    label: str,
    e_obs: tuple[Any, ...],
    g_obs: tuple[Any, ...],
    *,
    check_exc_identity: bool = False,
    exp_arg_ids: dict[int, int] | None = None,
    got_arg_ids: dict[int, int] | None = None,
) -> tuple[str, str] | None:
    """Return `(mismatch_kind, detail)` if two observations differ, else `None`."""
    ek, ev = e_obs[0], e_obs[1]
    gk, gv = g_obs[0], g_obs[1]
    if ek != gk:
        return ("kind", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
    if ek == "val" and not values_equal(ev, gv, None, exp_arg_ids, got_arg_ids):
        kind = "alias" if (exp_arg_ids or got_arg_ids) and values_equal(ev, gv) else "val"
        return (kind, f"{label} expected={fmt_val(ev)} got={fmt_val(gv)}")
    if ek == "exc":
        if (check_exc_identity and ev is not gv) or (
            ev.__module__,
            ev.__qualname__,
        ) != (gv.__module__, gv.__qualname__):
            return ("exc", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
        ea = e_obs[2] if len(e_obs) > 2 else ()
        ga = g_obs[2] if len(g_obs) > 2 else ()
        if not values_equal(ea, ga, None, exp_arg_ids, got_arg_ids):
            kind = "alias" if (exp_arg_ids or got_arg_ids) and values_equal(ea, ga) else "args"
            return (kind, f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
        el = e_obs[3] if len(e_obs) > 3 else None
        gl = g_obs[3] if len(g_obs) > 3 else None
        if el is not None and gl is not None and el != gl:
            return ("line", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
    return None


def refcounts(objs: list[Any] | tuple[Any, ...]) -> list[int]:
    """Snapshot `sys.getrefcount` for every object in `objs`."""
    return [sys.getrefcount(o) for o in objs]


def detach_obs(
    obs: tuple[Any, ...],
    arg_ids: dict[int, int],
) -> tuple[tuple[Any, ...], dict[int, int]]:
    """Clone builtin containers in `obs` (preserving cycles/sharing) and remap `arg_ids`."""
    memo: dict[int, Any] = {}
    out_ids: dict[int, int] = {}

    def _clone(obj: Any) -> Any:
        oid = id(obj)
        if oid in memo:
            return memo[oid]
        ot = type(obj)
        if _has_base(ot, list):
            c = list.__new__(ot)
            memo[oid] = c
            if oid in arg_ids:
                out_ids[id(c)] = arg_ids[oid]
            list.extend(c, [_clone(x) for x in list.__iter__(obj)])
            return c
        if _has_base(ot, dict):
            c = dict.__new__(ot)
            memo[oid] = c
            if oid in arg_ids:
                out_ids[id(c)] = arg_ids[oid]
            for k, v in dict.items(obj):
                dict.__setitem__(c, _clone(k), _clone(v))
            return c
        if _has_base(ot, tuple):
            c = tuple.__new__(ot, [_clone(x) for x in tuple.__iter__(obj)])
            memo[oid] = c
            return c
        if _has_base(ot, set):
            c = set.__new__(ot)
            memo[oid] = c
            if oid in arg_ids:
                out_ids[id(c)] = arg_ids[oid]
            for x in [_clone(v) for v in set.__iter__(obj)]:
                set.add(c, x)
            return c
        if _has_base(ot, frozenset):
            c = frozenset.__new__(ot, [_clone(x) for x in frozenset.__iter__(obj)])
            memo[oid] = c
            return c
        if _has_base(ot, bytearray):
            c = bytearray(obj) if ot is bytearray else ot(bytes(obj))
            memo[oid] = c
            if oid in arg_ids:
                out_ids[id(c)] = arg_ids[oid]
            return c
        return obj

    if obs[0] == "val":
        return ("val", _clone(obs[1])), out_ids
    args = _clone(obs[2]) if len(obs) > 2 else ()
    line = obs[3] if len(obs) > 3 else None
    return ("exc", obs[1], args, line), out_ids
