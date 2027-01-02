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


_NAN_KEY = b"nan"


def _rollback_maps(
    seen: dict[tuple[int, int], None],
    e2g: dict[int, int],
    g2e: dict[int, int],
    mark: tuple[int, int, int],
) -> None:
    s_mark, e_mark, g_mark = mark
    while len(seen) > s_mark:
        seen.popitem()
    while len(e2g) > e_mark:
        e2g.popitem()
    while len(g2e) > g_mark:
        g2e.popitem()


def _bind_pair(
    e_id: int,
    g_id: int,
    seen: dict[tuple[int, int], None],
    e2g: dict[int, int],
    g2e: dict[int, int],
) -> bool | None:
    pair = (e_id, g_id)
    if pair in seen:
        return True
    prev_g = e2g.get(e_id)
    if prev_g is not None and prev_g != g_id:
        return False
    prev_e = g2e.get(g_id)
    if prev_e is not None and prev_e != e_id:
        return False
    seen[pair] = None
    e2g[e_id] = g_id
    g2e[g_id] = e_id
    return None


def _all_exact_hashable(items: Any) -> bool:
    for x in items:
        tx = type(x)
        if tx is not int and tx is not str and tx is not bytes:
            return False
    return True


def _exact_scalar_key(x: Any) -> tuple[Any, ...] | None:
    tx = type(x)
    if tx is float:
        return (2, _NAN_KEY if math.isnan(x) else struct.pack("!d", x))
    if tx is int:
        return (0, x)
    if tx is bool:
        return (1, x)
    if tx is str:
        return (3, x)
    if tx is bytes:
        return (4, x)
    if x is None:
        return (5, None)
    if tx is complex:
        r_key = _NAN_KEY if math.isnan(x.real) else struct.pack("!d", x.real)
        i_key = _NAN_KEY if math.isnan(x.imag) else struct.pack("!d", x.imag)
        return (6, r_key, i_key)
    return None


def _exact_set_counts(items: tuple[Any, ...]) -> dict[tuple[Any, ...], int] | None:
    counts: dict[tuple[Any, ...], int] = {}
    for x in items:
        key = _exact_scalar_key(x)
        if key is None:
            return None
        counts[key] = counts.get(key, 0) + 1
    return counts


def values_equal(
    exp: Any,
    got: Any,
    _seen: dict[tuple[int, int], None] | None = None,
    _maps: tuple[dict[int, int], dict[int, int]] | None = None,
) -> bool:
    """Compare two Python values strictly by exact type, float bits, and container structure."""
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
        seen = {} if _seen is None else _seen
        e2g, g2e = ({}, {}) if _maps is None else _maps
        mark = (len(seen), len(e2g), len(g2e))
        bound = _bind_pair(id(exp), id(got), seen, e2g, g2e)
        if bound is not None:
            return bound
        ok = bytearray.__eq__(exp, got) is True
        if not ok:
            _rollback_maps(seen, e2g, g2e, mark)
        return ok
    if _has_base(exp_ty, tuple) or _has_base(exp_ty, list):
        is_tup = _has_base(exp_ty, tuple)
        seq_len = tuple.__len__ if is_tup else list.__len__
        seq_iter = tuple.__iter__ if is_tup else list.__iter__
        el = seq_len(exp)
        if el != seq_len(got):
            return False
        seen = {} if _seen is None else _seen
        e2g, g2e = ({}, {}) if _maps is None else _maps
        maps = (e2g, g2e)
        mark = (len(seen), len(e2g), len(g2e))
        if is_tup and el == 0:
            return True
        bound = _bind_pair(id(exp), id(got), seen, e2g, g2e)
        if bound is not None:
            return bound
        ok = all(values_equal(a, b, seen, maps) for a, b in zip(seq_iter(exp), seq_iter(got)))
        if not ok:
            _rollback_maps(seen, e2g, g2e, mark)
        return ok
    if _has_base(exp_ty, dict):
        if dict.__len__(exp) != dict.__len__(got):
            return False
        seen = {} if _seen is None else _seen
        e2g, g2e = ({}, {}) if _maps is None else _maps
        maps = (e2g, g2e)
        mark = (len(seen), len(e2g), len(g2e))
        bound = _bind_pair(id(exp), id(got), seen, e2g, g2e)
        if bound is not None:
            return bound
        ok = all(
            values_equal(ek, gk, seen, maps) and values_equal(ev, gv, seen, maps)
            for (ek, ev), (gk, gv) in zip(dict.items(exp), dict.items(got))
        )
        if not ok:
            _rollback_maps(seen, e2g, g2e, mark)
        return ok
    if _has_base(exp_ty, set) or _has_base(exp_ty, frozenset):
        is_set = _has_base(exp_ty, set)
        s_len = set.__len__ if is_set else frozenset.__len__
        s_iter = set.__iter__ if is_set else frozenset.__iter__
        if s_len(exp) != s_len(got):
            return False
        seen = {} if _seen is None else _seen
        e2g, g2e = ({}, {}) if _maps is None else _maps
        maps = (e2g, g2e)
        outer_mark = (len(seen), len(e2g), len(g2e))
        pair = (id(exp), id(got))
        if is_set:
            bound = _bind_pair(pair[0], pair[1], seen, e2g, g2e)
            if bound is not None:
                return bound
        elif pair in seen:
            return True
        else:
            seen[pair] = None
        if (exp_ty is set or exp_ty is frozenset) and _all_exact_hashable(s_iter(exp)) and _all_exact_hashable(s_iter(got)):
            ok = (set.__eq__ if is_set else frozenset.__eq__)(exp, got)
            if not ok:
                _rollback_maps(seen, e2g, g2e, outer_mark)
            return ok
        e_items = tuple(s_iter(exp))
        g_items = tuple(s_iter(got))
        if _all_exact_hashable(e_items) and _all_exact_hashable(g_items):
            ok = set(e_items) == set(g_items)
            if not ok:
                _rollback_maps(seen, e2g, g2e, outer_mark)
            return ok
        e_counts = _exact_set_counts(e_items)
        g_counts = _exact_set_counts(g_items) if e_counts is not None else None
        if e_counts is not None and g_counts is not None:
            ok = e_counts == g_counts
            if not ok:
                _rollback_maps(seen, e2g, g2e, outer_mark)
            return ok
        unmatched = list(g_items)
        # Pass 1: lock exact identity / already-bound correspondences before trying arbitrary equal items.
        e_rem: list[Any] = []
        for item in e_items:
            item_id = id(item)
            bound_g = e2g.get(item_id)
            pref: int | None = None
            for i, cand in enumerate(unmatched):
                cid = id(cand)
                if cid == item_id or (bound_g is not None and cid == bound_g):
                    pref = i
                    break
            if pref is not None:
                trial_mark = (len(seen), len(e2g), len(g2e))
                if values_equal(item, unmatched[pref], seen, maps):
                    unmatched.pop(pref)
                    continue
                _rollback_maps(seen, e2g, g2e, trial_mark)
            e_rem.append(item)
        # Pass 2: match remaining ambiguous items with full LIFO rollback on rejected trials.
        for item in e_rem:
            hit: int | None = None
            for i, cand in enumerate(unmatched):
                trial_mark = (len(seen), len(e2g), len(g2e))
                if values_equal(item, cand, seen, maps):
                    hit = i
                    break
                _rollback_maps(seen, e2g, g2e, trial_mark)
            if hit is None:
                _rollback_maps(seen, e2g, g2e, outer_mark)
                return False
            unmatched.pop(hit)
        return True
    return bool(exp == got)


def fmt_val(v: Any, _seen: set[int] | None = None, _budget: list[int] | None = None) -> str:
    """Format a value with its exact type and float bits, bounded for large/shared DAGs."""
    budget = [64] if _budget is None else _budget
    budget[0] -= 1
    if budget[0] < 0:
        return "..."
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
            inner = ", ".join(fmt_val(x, seen, budget) for x in tuple.__iter__(v)) + (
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
            inner = ", ".join(fmt_val(x, seen, budget) for x in list.__iter__(v))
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
            inner = ", ".join(
                f"{fmt_val(k, seen, budget)}: {fmt_val(val, seen, budget)}" for k, val in dict.items(v)
            )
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
            parts = sorted(fmt_val(x, seen, budget) for x in s_iter(v))
            return "{" + ", ".join(parts) + f"}}<{tname}>"
        finally:
            seen.discard(vid)
    return f"{v!r}<{tname}>"


def fmt_diff_pair(
    exp: Any,
    got: Any,
    path: str = "$",
    _seen: set[tuple[int, int]] | None = None,
    _cmp_state: tuple[dict[tuple[int, int], None], tuple[dict[int, int], dict[int, int]]] | None = None,
) -> tuple[str, str, str]:
    """Locate the first differing leaf path and format both sides with bounded output."""
    exp_ty = type(exp)
    if exp_ty is type(got):
        seen = set() if _seen is None else _seen
        cmp_seen, cmp_maps = ({}, ({}, {})) if _cmp_state is None else _cmp_state
        cmp_state = (cmp_seen, cmp_maps)
        pair = (id(exp), id(got))
        if pair not in seen:
            if _has_base(exp_ty, tuple) or _has_base(exp_ty, list):
                is_tup = _has_base(exp_ty, tuple)
                seq_len = tuple.__len__ if is_tup else list.__len__
                seq_iter = tuple.__iter__ if is_tup else list.__iter__
                el, gl = seq_len(exp), seq_len(got)
                if el != gl:
                    return (f"{path}.len", f"{el}", f"{gl}")
                seen.add(pair)
                for idx, (a, b) in enumerate(zip(seq_iter(exp), seq_iter(got))):
                    if not values_equal(a, b, cmp_seen, cmp_maps):
                        return fmt_diff_pair(a, b, f"{path}[{idx}]", seen, cmp_state)
                return (f"{path} (alias/sharing)", fmt_val(exp), fmt_val(got))
            if _has_base(exp_ty, dict):
                el, gl = dict.__len__(exp), dict.__len__(got)
                if el != gl:
                    return (f"{path}.len", f"{el}", f"{gl}")
                seen.add(pair)
                for idx, ((ek, ev), (gk, gv)) in enumerate(zip(dict.items(exp), dict.items(got))):
                    if not values_equal(ek, gk, cmp_seen, cmp_maps):
                        return fmt_diff_pair(ek, gk, f"{path}.key[{idx}]", seen, cmp_state)
                    if not values_equal(ev, gv, cmp_seen, cmp_maps):
                        return fmt_diff_pair(ev, gv, f"{path}[{fmt_val(ek)}]", seen, cmp_state)
                return (f"{path} (alias/sharing)", fmt_val(exp), fmt_val(got))
            if _has_base(exp_ty, set) or _has_base(exp_ty, frozenset):
                is_set = _has_base(exp_ty, set)
                s_len = set.__len__ if is_set else frozenset.__len__
                s_iter = set.__iter__ if is_set else frozenset.__iter__
                el, gl = s_len(exp), s_len(got)
                if el != gl:
                    return (f"{path}.len", f"{el}", f"{gl}")
                seen.add(pair)
                e_items, g_items = tuple(s_iter(exp)), tuple(s_iter(got))
                e_counts = _exact_set_counts(e_items)
                g_counts = _exact_set_counts(g_items) if e_counts is not None else None
                if e_counts is not None and g_counts is not None:
                    e_rem_c = dict(g_counts)
                    missing: list[str] = []
                    for x in e_items:
                        k = _exact_scalar_key(x)
                        assert k is not None
                        if e_rem_c.get(k, 0) > 0:
                            e_rem_c[k] -= 1
                        elif len(missing) < 4:
                            missing.append(fmt_val(x))
                    g_rem_c = dict(e_counts)
                    extra: list[str] = []
                    for x in g_items:
                        k = _exact_scalar_key(x)
                        assert k is not None
                        if g_rem_c.get(k, 0) > 0:
                            g_rem_c[k] -= 1
                        elif len(extra) < 4:
                            extra.append(fmt_val(x))
                    if missing or extra:
                        return (
                            f"{path} (set diff)",
                            f"missing=[{', '.join(missing)}]",
                            f"extra=[{', '.join(extra)}]",
                        )
                else:
                    unm_g = list(g_items)
                    missing = []
                    for item in e_items:
                        hit = next((i for i, c in enumerate(unm_g) if values_equal(item, c)), None)
                        if hit is not None:
                            unm_g.pop(hit)
                        elif len(missing) < 4:
                            missing.append(fmt_val(item))
                    extra = [fmt_val(x) for x in unm_g[:4]]
                    if missing or extra:
                        return (
                            f"{path} (set diff)",
                            f"missing=[{', '.join(missing)}]",
                            f"extra=[{', '.join(extra)}]",
                        )
                return (f"{path} (alias/sharing)", fmt_val(exp), fmt_val(got))
    return (path, fmt_val(exp), fmt_val(got))


def capture_obs(fn: Callable[..., Any], args: list[Any] | tuple[Any, ...]) -> tuple[str, Any]:
    """Invoke `fn(*args)` and return `('val', res)` or `('exc', cls, args, tb_lineno)`."""
    try:
        return ("val", fn(*args))
    except KeyboardInterrupt:
        raise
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
) -> tuple[str, str] | None:
    """Return `(mismatch_kind, detail)` if two observations differ, else `None`."""
    ek, ev = e_obs[0], e_obs[1]
    gk, gv = g_obs[0], g_obs[1]
    if ek != gk:
        return ("kind", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
    if ek == "val" and not values_equal(ev, gv):
        path, e_str, g_str = fmt_diff_pair(ev, gv)
        return ("val", f"{label} {path} expected={e_str} got={g_str}")
    if ek == "exc":
        if (check_exc_identity and ev is not gv) or (
            ev.__module__,
            ev.__qualname__,
        ) != (gv.__module__, gv.__qualname__):
            return ("exc", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
        ea = e_obs[2] if len(e_obs) > 2 else ()
        ga = g_obs[2] if len(g_obs) > 2 else ()
        if not values_equal(ea, ga):
            path, e_str, g_str = fmt_diff_pair(ea, ga, "args")
            return ("args", f"{label} EXC({ev.__module__}.{ev.__qualname__} {path}) expected={e_str} got={g_str}")
        el = e_obs[3] if len(e_obs) > 3 else None
        gl = g_obs[3] if len(g_obs) > 3 else None
        if el is not None and gl is not None and el != gl:
            return ("line", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
    return None


def refcounts(objs: list[Any] | tuple[Any, ...]) -> list[int]:
    """Snapshot `sys.getrefcount` for every object in `objs`."""
    return [sys.getrefcount(o) for o in objs]
