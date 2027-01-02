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


def values_equal(exp: Any, got: Any, _seen: dict[tuple[int, int], None] | None = None) -> bool:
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
        return all(values_equal(a, b, seen) for a, b in zip(seq_iter(exp), seq_iter(got)))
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
            values_equal(ek, gk, seen) and values_equal(ev, gv, seen)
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
                if values_equal(item, cand, seen):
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
) -> tuple[str, str] | None:
    """Return `(mismatch_kind, detail)` if two observations differ, else `None`."""
    ek, ev = e_obs[0], e_obs[1]
    gk, gv = g_obs[0], g_obs[1]
    if ek != gk:
        return ("kind", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
    if ek == "val" and not values_equal(ev, gv):
        return ("val", f"{label} expected={fmt_val(ev)} got={fmt_val(gv)}")
    if ek == "exc":
        if (check_exc_identity and ev is not gv) or (
            ev.__module__,
            ev.__qualname__,
        ) != (gv.__module__, gv.__qualname__):
            return ("exc", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
        ea = e_obs[2] if len(e_obs) > 2 else ()
        ga = g_obs[2] if len(g_obs) > 2 else ()
        if not values_equal(ea, ga):
            return ("args", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
        el = e_obs[3] if len(e_obs) > 3 else None
        gl = g_obs[3] if len(g_obs) > 3 else None
        if el is not None and gl is not None and el != gl:
            return ("line", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
    return None


def refcounts(objs: list[Any] | tuple[Any, ...]) -> list[int]:
    """Snapshot `sys.getrefcount` for every object in `objs`."""
    return [sys.getrefcount(o) for o in objs]


def obs_ownership_sig(
    obs: tuple[Any, ...],
    targets: list[Any] | tuple[Any, ...],
) -> tuple[list[int], list[tuple[tuple[int | str, ...], int]], list[tuple[tuple[int | str, ...], int]]]:
    """Return `(alias_counts, alias_paths, wrapper_ext_rcs)` for target containers in `obs`."""
    if not targets:
        return [], [], []
    id_to_slot: dict[int, int] = {id(t): i for i, t in enumerate(targets)}
    counts = [0] * len(targets)
    alias_paths: list[tuple[tuple[int | str, ...], int]] = []
    root = obs[1] if obs[0] == "val" else (obs[2] if len(obs) > 2 else ())
    # Pass 1: traverse builtin containers outside `targets`, counting incoming in-obs edges
    # and collecting exact target-alias paths plus parent links for ancestor wrappers.
    objs: dict[int, Any] = {}
    first_path: dict[int, tuple[int | str, ...]] = {}
    in_obs_edges: dict[int, int] = {}
    children: dict[int, list[int]] = {}
    target_holders: set[int] = set()
    parents: dict[int, list[int]] = {}

    def _children_of(obj: Any) -> list[tuple[int | str, Any]] | None:
        ot = type(obj)
        if _has_base(ot, tuple):
            return list(enumerate(tuple.__iter__(obj)))
        if _has_base(ot, list):
            return list(enumerate(list.__iter__(obj)))
        if _has_base(ot, dict):
            out: list[tuple[int | str, Any]] = []
            for idx, (k, v) in enumerate(dict.items(obj)):
                out.append((f"k{idx}", k))
                out.append((f"v{idx}", v))
            return out
        if _has_base(ot, set):
            return [(f"s{idx}", x) for idx, x in enumerate(set.__iter__(obj))]
        if _has_base(ot, frozenset):
            return [(f"f{idx}", x) for idx, x in enumerate(frozenset.__iter__(obj))]
        return None

    stack: list[tuple[tuple[int | str, ...], int | None, Any]] = [((), None, root)]
    while stack:
        path, pid, obj = stack.pop()
        oid = id(obj)
        slot = id_to_slot.get(oid)
        if slot is not None:
            counts[slot] += 1
            alias_paths.append((path, slot))
            if pid is not None:
                target_holders.add(pid)
            continue
        kids = _children_of(obj)
        if kids is None:
            continue
        in_obs_edges[oid] = in_obs_edges.get(oid, 0) + 1
        if pid is not None:
            parents.setdefault(oid, []).append(pid)
        if oid in objs:
            continue
        objs[oid] = obj
        first_path[oid] = path
        children[oid] = []
        for edge, child in kids:
            cid = id(child)
            children[oid].append(cid)
            stack.append(((*path, edge), oid, child))

    # Propagate reachability backward so only wrappers that can keep a target alive are checked.
    ancestors = set(target_holders)
    work = list(target_holders)
    while work:
        cur = work.pop()
        for p in parents.get(cur, ()):
            if p not in ancestors:
                ancestors.add(p)
                work.append(p)

    # Compute external refcounts (`sys.getrefcount` minus local holders + in-obs edges).
    # Local holders inside this loop for each `obj`: `objs` (1) + `obj` (1) + `getrefcount` arg (1) +
    # `stack` cleared (0) + `root` (0 if root is obs[1]/obs[2], wait: root holds 1 when oid==id(root)) +
    # `obs` tuple itself already counted by `in_obs_edges[id(root)] == 1`.
    root_id = id(root)
    wrapper_rcs: list[tuple[tuple[int | str, ...], int]] = []
    for oid in ancestors:
        obj = objs[oid]
        local_refs = 3 + (1 if oid == root_id else 0)
        ext_rc = sys.getrefcount(obj) - local_refs - in_obs_edges[oid]
        wrapper_rcs.append((first_path[oid], ext_rc))
    alias_paths.sort()
    wrapper_rcs.sort()
    return counts, alias_paths, wrapper_rcs
