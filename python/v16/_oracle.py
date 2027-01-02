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
    conflicts: set[int] | None = None,
) -> bool | None:
    pair = (e_id, g_id)
    if pair in seen:
        return True
    prev_g = e2g.get(e_id)
    if prev_g is not None and prev_g != g_id:
        if conflicts is not None:
            conflicts.update((e_id, prev_g, g_id))
        return False
    prev_e = g2e.get(g_id)
    if prev_e is not None and prev_e != e_id:
        if conflicts is not None:
            conflicts.update((g_id, prev_e, e_id))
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


def _partition_set_items(items: tuple[Any, ...]) -> tuple[dict[tuple[Any, ...], int], list[Any]]:
    counts: dict[tuple[Any, ...], int] = {}
    rest: list[Any] = []
    for x in items:
        key = _exact_scalar_key(x)
        if key is None:
            rest.append(x)
        else:
            counts[key] = counts.get(key, 0) + 1
    return counts, rest


def _scalar_count_diff(
    e_items: tuple[Any, ...],
    g_items: tuple[Any, ...],
    e_counts: dict[tuple[Any, ...], int],
    g_counts: dict[tuple[Any, ...], int],
    limit: int = 4,
) -> tuple[list[Any], list[Any]]:
    rem_g = dict(g_counts)
    missing: list[Any] = []
    for x in e_items:
        k = _exact_scalar_key(x)
        if k is None:
            continue
        if rem_g.get(k, 0) > 0:
            rem_g[k] -= 1
        elif len(missing) < limit:
            missing.append(x)
    rem_e = dict(e_counts)
    extra: list[Any] = []
    for x in g_items:
        k = _exact_scalar_key(x)
        if k is None:
            continue
        if rem_e.get(k, 0) > 0:
            rem_e[k] -= 1
        elif len(extra) < limit:
            extra.append(x)
    return missing, extra


def _pair_by_identity(
    e_rest: list[Any],
    g_rest: list[Any],
    e2g: dict[int, int],
    g2e: dict[int, int],
) -> tuple[list[Any], list[Any]]:
    g_by_id = {id(c): i for i, c in enumerate(g_rest)}
    g_used = [False] * len(g_rest)
    rem_e: list[Any] = []
    for item in e_rest:
        item_id = id(item)
        bound_g = e2g.get(item_id)
        idx: int | None = None
        if bound_g is not None:
            cand_i = g_by_id.get(bound_g)
            if cand_i is not None and not g_used[cand_i]:
                idx = cand_i
        if idx is None:
            cand_i = g_by_id.get(item_id)
            if cand_i is not None and not g_used[cand_i] and item_id not in g2e:
                idx = cand_i
        if idx is not None:
            g_used[idx] = True
        else:
            rem_e.append(item)
    rem_g = [c for i, c in enumerate(g_rest) if not g_used[i]]
    return rem_e, rem_g


def _match_set_backtrack(
    e_rem: list[Any],
    idx: int,
    g_unm: list[Any],
    work_tail: list[tuple[Any, Any]],
    seen: dict[tuple[int, int], None],
    e2g: dict[int, int],
    g2e: dict[int, int],
    conflicts: set[int] | None,
    set_matches: dict[tuple[int, int], tuple[list[Any], list[Any]]] | None,
    best: list[Any] | None,
) -> bool:
    frames: list[list[Any]] = [[idx, g_unm, 0, None]]
    n_rem = len(e_rem)
    while frames:
        fr = frames[-1]
        cur_idx, cur_unm, pos, active_mark = fr
        if active_mark is not None:
            _rollback_maps(seen, e2g, g2e, active_mark)
            fr[3] = None
        if cur_idx == n_rem:
            tail_mark = (len(seen), len(e2g), len(g2e))
            tail_conflicts: set[int] = set()
            if _eq_worklist(list(work_tail), seen, e2g, g2e, tail_conflicts, set_matches):
                return True
            if conflicts is not None and tail_conflicts:
                conflicts.update(tail_conflicts)
            _rollback_maps(seen, e2g, g2e, tail_mark)
            if not tail_conflicts:
                # Trailing failure does not depend on any binding chosen in this set.
                return False
            frames.pop()
            continue
        if pos >= len(cur_unm):
            frames.pop()
            continue
        cand = cur_unm[pos]
        fr[2] = pos + 1
        trial_mark = (len(seen), len(e2g), len(g2e))
        if _eq_worklist([(e_rem[cur_idx], cand)], seen, e2g, g2e, conflicts, set_matches):
            fr[3] = trial_mark
            next_unm = cur_unm[:pos] + cur_unm[pos + 1 :]
            left = n_rem - (cur_idx + 1)
            if best is not None and left < best[0]:
                best[0] = left
                best[1] = list(e_rem[cur_idx + 1 :])
                best[2] = list(next_unm)
            frames.append([cur_idx + 1, next_unm, 0, None])
        else:
            _rollback_maps(seen, e2g, g2e, trial_mark)
    return False


def _match_set_pair(
    pair: tuple[int, int],
    exp: Any,
    got: Any,
    exp_ty: type,
    is_set: bool,
    work_tail: list[tuple[Any, Any]],
    seen: dict[tuple[int, int], None],
    e2g: dict[int, int],
    g2e: dict[int, int],
    conflicts: set[int] | None,
    set_matches: dict[tuple[int, int], tuple[list[Any], list[Any]]] | None,
) -> bool | None:
    """Return None if matched without touching work_tail, True if work_tail passed, else False."""
    s_iter = set.__iter__ if is_set else frozenset.__iter__
    if (
        (exp_ty is set or exp_ty is frozenset)
        and _all_exact_hashable(s_iter(exp))
        and _all_exact_hashable(s_iter(got))
    ):
        if (set.__eq__ if is_set else frozenset.__eq__)(exp, got):
            return None
        if set_matches is not None:
            e_items = tuple(s_iter(exp))
            g_items = tuple(s_iter(got))
            e_counts, _ = _partition_set_items(e_items)
            g_counts, _ = _partition_set_items(g_items)
            set_matches[pair] = _scalar_count_diff(e_items, g_items, e_counts, g_counts)
        return False
    e_items = tuple(s_iter(exp))
    g_items = tuple(s_iter(got))
    e_counts, e_rest = _partition_set_items(e_items)
    g_counts, g_rest = _partition_set_items(g_items)
    if e_counts != g_counts or len(e_rest) != len(g_rest):
        if set_matches is not None:
            miss_sc, ext_sc = _scalar_count_diff(e_items, g_items, e_counts, g_counts)
            rem_e, rem_g = _pair_by_identity(e_rest, g_rest, e2g, g2e)
            set_matches[pair] = ((miss_sc + rem_e)[:4], (ext_sc + rem_g)[:4])
        return False
    if not e_rest:
        return None

    opt_mark = (len(seen), len(e2g), len(g2e))
    g_by_id = {id(c): i for i, c in enumerate(g_rest)}
    g_used = [False] * len(g_rest)
    e_rem: list[Any] = []
    # (item, cand, g_idx, e_start, e_end, g_start, g_end)
    opt_records: list[tuple[Any, Any, int, int, int, int, int]] = []
    for item in e_rest:
        item_id = id(item)
        bound_g = e2g.get(item_id)
        pref: int | None = None
        if bound_g is not None:
            cand_i = g_by_id.get(bound_g)
            if cand_i is not None and not g_used[cand_i]:
                pref = cand_i
        if pref is None:
            cand_i = g_by_id.get(item_id)
            if cand_i is not None and not g_used[cand_i] and item_id not in g2e:
                pref = cand_i
        if pref is not None:
            trial_mark = (len(seen), len(e2g), len(g2e))
            cand = g_rest[pref]
            if _eq_worklist([(item, cand)], seen, e2g, g2e, conflicts, set_matches):
                g_used[pref] = True
                opt_records.append(
                    (item, cand, pref, trial_mark[1], len(e2g), trial_mark[2], len(g2e))
                )
                continue
            _rollback_maps(seen, e2g, g2e, trial_mark)
        e_rem.append(item)

    g_unm = [c for i, c in enumerate(g_rest) if not g_used[i]]
    sub_conflicts: set[int] = set()
    best: list[Any] | None = (
        [len(e_rem), list(e_rem), list(g_unm)] if set_matches is not None else None
    )
    if _match_set_backtrack(
        e_rem, 0, g_unm, work_tail, seen, e2g, g2e, sub_conflicts, set_matches, best
    ):
        return True

    if opt_records and sub_conflicts:
        e_keys = list(e2g.keys())
        g_keys = list(g2e.keys())
        fixed_recs: list[tuple[Any, Any]] = []
        retry_e: list[Any] = list(e_rem)
        retry_g: list[Any] = list(g_unm)
        for item, cand, _gi, e_s, e_e, g_s, g_e in opt_records:
            touched = (
                id(item) in sub_conflicts
                or id(cand) in sub_conflicts
                or any(k in sub_conflicts for k in e_keys[e_s:e_e])
                or any(k in sub_conflicts for k in g_keys[g_s:g_e])
            )
            if touched:
                retry_e.append(item)
                retry_g.append(cand)
            else:
                fixed_recs.append((item, cand))
        if len(retry_e) > len(e_rem):
            _rollback_maps(seen, e2g, g2e, opt_mark)
            fixed_ok = True
            for item, cand in fixed_recs:
                if not _eq_worklist([(item, cand)], seen, e2g, g2e, sub_conflicts, set_matches):
                    fixed_ok = False
                    break
            if fixed_ok and _match_set_backtrack(
                retry_e, 0, retry_g, work_tail, seen, e2g, g2e, sub_conflicts, set_matches, best
            ):
                return True

    if conflicts is not None and sub_conflicts:
        conflicts.update(sub_conflicts)
    if set_matches is not None and best is not None:
        set_matches[pair] = (best[1][:4], best[2][:4])
    return False


def _eq_worklist(
    work: list[tuple[Any, Any]],
    seen: dict[tuple[int, int], None],
    e2g: dict[int, int],
    g2e: dict[int, int],
    conflicts: set[int] | None,
    set_matches: dict[tuple[int, int], tuple[list[Any], list[Any]]] | None,
) -> bool:
    while work:
        exp, got = work.pop()
        exp_ty = type(exp)
        if exp_ty is not type(got):
            return False
        if _has_base(exp_ty, float):
            if not (
                (math.isnan(exp) and math.isnan(got))
                or (struct.pack("!d", exp) == struct.pack("!d", got))
            ):
                return False
            continue
        if _has_base(exp_ty, complex):
            er, ei = complex.__getnewargs__(exp)
            gr, gi = complex.__getnewargs__(got)
            work.append((ei, gi))
            work.append((er, gr))
            continue
        if _has_base(exp_ty, int):
            if int.__eq__(exp, got) is not True:
                return False
            continue
        if _has_base(exp_ty, str):
            if str.__eq__(exp, got) is not True:
                return False
            continue
        if _has_base(exp_ty, bytes):
            if bytes.__eq__(exp, got) is not True:
                return False
            continue
        if _has_base(exp_ty, bytearray):
            bound = _bind_pair(id(exp), id(got), seen, e2g, g2e, conflicts)
            if bound is not None:
                if not bound:
                    return False
                continue
            if bytearray.__eq__(exp, got) is not True:
                return False
            continue
        if _has_base(exp_ty, tuple) or _has_base(exp_ty, list):
            is_tup = _has_base(exp_ty, tuple)
            seq_len = tuple.__len__ if is_tup else list.__len__
            seq_iter = tuple.__iter__ if is_tup else list.__iter__
            el = seq_len(exp)
            if el != seq_len(got):
                return False
            if is_tup and el == 0:
                continue
            bound = _bind_pair(id(exp), id(got), seen, e2g, g2e, conflicts)
            if bound is not None:
                if not bound:
                    return False
                continue
            pairs = list(zip(seq_iter(exp), seq_iter(got)))
            pairs.reverse()
            work.extend(pairs)
            continue
        if _has_base(exp_ty, dict):
            if dict.__len__(exp) != dict.__len__(got):
                return False
            bound = _bind_pair(id(exp), id(got), seen, e2g, g2e, conflicts)
            if bound is not None:
                if not bound:
                    return False
                continue
            items = list(zip(dict.items(exp), dict.items(got)))
            items.reverse()
            for (ek, ev), (gk, gv) in items:
                work.append((ev, gv))
                work.append((ek, gk))
            continue
        if _has_base(exp_ty, set) or _has_base(exp_ty, frozenset):
            is_set = _has_base(exp_ty, set)
            s_len = set.__len__ if is_set else frozenset.__len__
            el = s_len(exp)
            if el != s_len(got):
                return False
            if not is_set and el == 0:
                continue
            pair = (id(exp), id(got))
            bound = _bind_pair(pair[0], pair[1], seen, e2g, g2e, conflicts)
            if bound is not None:
                if not bound:
                    return False
                continue
            res = _match_set_pair(
                pair, exp, got, exp_ty, is_set, work, seen, e2g, g2e, conflicts, set_matches
            )
            if res is not None:
                return res
            continue
        if exp is got:
            continue
        if not bool(exp == got):
            return False
    return True


def values_equal(
    exp: Any,
    got: Any,
    _seen: dict[tuple[int, int], None] | None = None,
    _maps: tuple[dict[int, int], dict[int, int]] | None = None,
    *,
    _set_matches: dict[tuple[int, int], tuple[list[Any], list[Any]]] | None = None,
) -> bool:
    """Compare two Python values strictly by exact type, float bits, and container structure."""
    seen = {} if _seen is None else _seen
    e2g, g2e = ({}, {}) if _maps is None else _maps
    mark = (len(seen), len(e2g), len(g2e))
    ok = _eq_worklist([(exp, got)], seen, e2g, g2e, None, _set_matches)
    if not ok:
        _rollback_maps(seen, e2g, g2e, mark)
    return ok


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
    *,
    _set_matches: dict[tuple[int, int], tuple[list[Any], list[Any]]] | None = None,
) -> tuple[str, str, str]:
    """Locate the first differing leaf path and format both sides with bounded output."""
    exp_ty = type(exp)
    if exp_ty is type(got):
        seen = set() if _seen is None else _seen
        cmp_seen, cmp_maps = ({}, ({}, {})) if _cmp_state is None else _cmp_state
        cmp_state = (cmp_seen, cmp_maps)
        set_matches = {} if _set_matches is None else _set_matches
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
                    if not values_equal(a, b, cmp_seen, cmp_maps, _set_matches=set_matches):
                        return fmt_diff_pair(
                            a, b, f"{path}[{idx}]", seen, cmp_state, _set_matches=set_matches
                        )
                return (f"{path} (alias/sharing)", fmt_val(exp), fmt_val(got))
            if _has_base(exp_ty, dict):
                el, gl = dict.__len__(exp), dict.__len__(got)
                if el != gl:
                    return (f"{path}.len", f"{el}", f"{gl}")
                seen.add(pair)
                for idx, ((ek, ev), (gk, gv)) in enumerate(zip(dict.items(exp), dict.items(got))):
                    if not values_equal(ek, gk, cmp_seen, cmp_maps, _set_matches=set_matches):
                        return fmt_diff_pair(
                            ek, gk, f"{path}.key[{idx}]", seen, cmp_state, _set_matches=set_matches
                        )
                    if not values_equal(ev, gv, cmp_seen, cmp_maps, _set_matches=set_matches):
                        return fmt_diff_pair(
                            ev,
                            gv,
                            f"{path}[{fmt_val(ek)}]",
                            seen,
                            cmp_state,
                            _set_matches=set_matches,
                        )
                return (f"{path} (alias/sharing)", fmt_val(exp), fmt_val(got))
            if _has_base(exp_ty, set) or _has_base(exp_ty, frozenset):
                is_set = _has_base(exp_ty, set)
                s_len = set.__len__ if is_set else frozenset.__len__
                s_iter = set.__iter__ if is_set else frozenset.__iter__
                el, gl = s_len(exp), s_len(got)
                if el != gl:
                    return (f"{path}.len", f"{el}", f"{gl}")
                seen.add(pair)
                matched = set_matches.get(pair)
                if matched is None:
                    e_items, g_items = tuple(s_iter(exp)), tuple(s_iter(got))
                    e_counts, e_rest = _partition_set_items(e_items)
                    g_counts, g_rest = _partition_set_items(g_items)
                    miss_sc, ext_sc = _scalar_count_diff(e_items, g_items, e_counts, g_counts)
                    rem_e, rem_g = _pair_by_identity(e_rest, g_rest, cmp_maps[0], cmp_maps[1])
                    matched = ((miss_sc + rem_e)[:4], (ext_sc + rem_g)[:4])
                miss_items, ext_items = matched
                if miss_items or ext_items:
                    missing = [fmt_val(x) for x in miss_items[:4]]
                    extra = [fmt_val(x) for x in ext_items[:4]]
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
    if ek == "val":
        set_matches: dict[tuple[int, int], tuple[list[Any], list[Any]]] = {}
        if not values_equal(ev, gv, _set_matches=set_matches):
            path, e_str, g_str = fmt_diff_pair(ev, gv, _set_matches=set_matches)
            return ("val", f"{label} {path} expected={e_str} got={g_str}")
    if ek == "exc":
        if (check_exc_identity and ev is not gv) or (
            ev.__module__,
            ev.__qualname__,
        ) != (gv.__module__, gv.__qualname__):
            return ("exc", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
        ea = e_obs[2] if len(e_obs) > 2 else ()
        ga = g_obs[2] if len(g_obs) > 2 else ()
        exc_matches: dict[tuple[int, int], tuple[list[Any], list[Any]]] = {}
        if not values_equal(ea, ga, _set_matches=exc_matches):
            path, e_str, g_str = fmt_diff_pair(ea, ga, "args", _set_matches=exc_matches)
            return ("args", f"{label} EXC({ev.__module__}.{ev.__qualname__} {path}) expected={e_str} got={g_str}")
        el = e_obs[3] if len(e_obs) > 3 else None
        gl = g_obs[3] if len(g_obs) > 3 else None
        if el is not None and gl is not None and el != gl:
            return ("line", f"{label} expected={fmt_obs(e_obs)} got={fmt_obs(g_obs)}")
    return None


def refcounts(objs: list[Any] | tuple[Any, ...]) -> list[int]:
    """Snapshot `sys.getrefcount` for every object in `objs`."""
    return [sys.getrefcount(o) for o in objs]
