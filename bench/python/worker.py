# SPDX-License-Identifier: MIT
"""Authoritative 7-Operation / 17-Case CI Benchmark Worker for V16 Python 3.15+ JIT.

Managed portably via `uv` (`pyproject.toml` + `uv.lock`) and `nanobind` (`v16._bench_ref`).
Covers orthogonal compiler/runtime failure modes within a fast (<20s local / <35s CI) budget:
  1. awfy_oop     : DeltaBlue (megamorphic/polymorphic constraints), 6-Way PolyScheduler (4-way PIC + megamorphic), Bounce+Towers (field unboxing & linked stacks) [calls / latency]
  2. numeric_loops: CLBG N-Body, CLBG Spectral-Norm, PolyBench Jacobi-2D stencil [calls / latency]
  3. control_alloc: CLBG BinaryTrees + AWFY Storage, CLBG Fannkuch-Redux, AWFY Sieve + Queens [calls / latency]
  4. simd_buffers : PEP 3118 Highway Dot (1.28 MB/call f64), Narrow-Int Piano-Roll + Arrow Validity Bitmap RMW (130,560 B/call int16/uint8) [bytes / throughput]
  5. data_runtime : AWFY Pure-Python JSON Parser, Slotted/Dict Keyed Sort, SMF Format-1 MIDI Roundtrip (symusic-style), Heterogeneous Dict Event Grouping [calls / latency]
  6. jit_lifecycle: Cold Compile + Warmup Tax Gate (distinct bytecode/co_consts codegen per call) [calls / latency]
  7. interop      : C-Extension Boundary Mix + Rare MetaMessage Cold Exits (`@serial` in CI; `@t4` for local 3.15t 4-thread scaling) [calls / latency]

For local-only Tier-3 real-world ecosystem benchmarking (`pretty_midi` + `mido` vs `symusic`),
see `bench/local/bench_pretty_midi_vs_symusic.py` (never run in CI).
"""

import array
import hashlib
import math
import os
import pathlib
import random
import struct
import sys
import sysconfig
import threading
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


def _typed_canonical(val) -> str:
    t = type(val)
    if t is float:
        return "float:nan" if math.isnan(val) else f"float:{val.hex()}"
    if t is int:
        return f"int:{val}"
    if t is bool:
        return "bool:1" if val else "bool:0"
    if t is str:
        return f"str:{len(val)}:{val}"
    if t is bytes:
        return f"bytes:{len(val)}:{val.hex()}"
    if val is None:
        return "none"
    if t is tuple:
        inner = ",".join(_typed_canonical(x) for x in val)
        return f"tuple({len(val)}):[{inner}]"
    if t is list:
        inner = ",".join(_typed_canonical(x) for x in val)
        return f"list({len(val)}):[{inner}]"
    raise TypeError(f"Unsupported canonical benchmark output type: {t!r}")


def _strict_val_eq(got, exp) -> bool:
    if type(got) is not type(exp):
        return False
    t = type(exp)
    if t is float:
        if math.isnan(exp):
            return math.isnan(got)
        return got.hex() == exp.hex()
    if t is tuple or t is list:
        if len(got) != len(exp):
            return False
        return all(_strict_val_eq(g, e) for g, e in zip(got, exp))
    return got == exp


def _pick_audit_indices(batch: int) -> list[int]:
    if batch <= 4:
        return list(range(batch))
    r1 = int.from_bytes(os.urandom(4), "little") % batch
    r2 = int.from_bytes(os.urandom(4), "little") % batch
    return sorted({0, batch - 1, r1, r2})


class SlottedOrder:
    __slots__ = ("score", "bonus", "tag")

    def __init__(self, score: float, bonus: float, tag: int) -> None:
        self.score = score
        self.bonus = bonus
        self.tag = tag


class PriorityOrder(SlottedOrder):
    __slots__ = ("tier",)

    def __init__(self, score: float, bonus: float, tag: int, tier: int) -> None:
        super().__init__(score, bonus, tag)
        self.tier = tier


class PlainOrder:
    def __init__(self, score: float, bonus: float, tag: int, label: str) -> None:
        self.score = score
        self.bonus = bonus
        self.tag = tag
        if (tag & 1) == 0:
            self.label = label


def _clone_order_item(obj, new_bonus: float):
    t = type(obj)
    if t is SlottedOrder:
        return SlottedOrder(obj.score, new_bonus, obj.tag)
    if t is PriorityOrder:
        return PriorityOrder(obj.score, new_bonus, obj.tag, obj.tier)
    lbl = getattr(obj, "label", "ord")
    return PlainOrder(obj.score, new_bonus, obj.tag, lbl)


def _fold_order_tags(items: list) -> int:
    h = 0x9E3779B97F4A7C15
    for idx, obj in enumerate(items):
        term = (int(obj.tag) + idx + 1) & 0xFFFFFFFFFFFFFFFF
        h = ((h * 1315423911) ^ term) & 0x7FFFFFFFFFFFFFFF
    return h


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


def run_poly_scheduler(tasks: list, rounds: int, seed_bias: int) -> tuple[int, int]:
    state = seed_bias & 0xFFFF
    acc = state ^ 0x517CC1B727220A95
    nt = len(tasks)
    for r in range(rounds):
        pkt = (r * 17 + state) & 0xFFF
        t = tasks[(r + pkt) % nt]
        state = t.step(pkt, state)
        acc = ((acc * 1315423911) + state + pkt) & 0x7FFFFFFFFFFFFFFF
    return (state, acc)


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


def run_spectral_norm(n: int, u0: float) -> tuple[float, float]:
    u = [u0 + (i & 7) * 0.03125 for i in range(n)]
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
    return (math.sqrt(v_bv / vv), v_bv)


def _make_jacobi_pair(
    n: int, bias_a: float, bias_b: float
) -> tuple[list[list[float]], list[list[float]]]:
    a = [[(i * (j + 2.0) + bias_a) / n for j in range(n)] for i in range(n)]
    b = [[(i * (j + 3.0) + bias_b) / n for j in range(n)] for i in range(n)]
    return (a, b)


def run_jacobi_2d_inplace(
    a: list[list[float]], b: list[list[float]], steps: int
) -> None:
    n = len(a)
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


def _fold_jacobi_caller_grids(
    a: list[list[float]], b: list[list[float]]
) -> tuple[float, float]:
    n = len(a)
    acc_a = 0.0
    acc_b = 0.0
    for i in range(1, n - 1):
        ra = a[i]
        rb = b[i]
        wi = i * 0.03125 + 0.5
        for j in range(1, n - 1):
            w = wi + (j & 7) * 0.0625
            acc_a += ra[j] * w
            acc_b += rb[j] * (w + 0.125)
    return (acc_a, acc_b)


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
    rng._seed = (74755 + seed_val) & 65535
    st = awfy_storage_mod.Storage()
    st._count = 0
    st._build_tree_depth(6, rng)
    t_sum = _check_py_tree(_make_py_tree(8, seed_val + 1))
    return st._count + t_sum


def run_fannkuch_redux(n: int, rot: int, swap_token: int) -> tuple[int, int, int]:
    perm1 = [(i + rot) % n for i in range(n)]
    s0 = swap_token % n
    s1 = (s0 + 1 + ((swap_token >> 3) % (n - 1))) % n
    perm1[s0], perm1[s1] = perm1[s1], perm1[s0]
    weight = swap_token * 17 + 3
    count = [0] * n
    max_flips = 0
    checksum = 0
    prefix_trace = 0
    visited = 0
    r = n
    sign = 1
    while True:
        while r != 1:
            count[r - 1] = r
            r -= 1
        perm = perm1[:]
        f = perm[0]
        flips = 0
        if f != 0:
            while f != 0:
                perm[: f + 1] = perm[f::-1]
                flips += 1
                f = perm[0]
            if flips > max_flips:
                max_flips = flips
            checksum += flips if sign > 0 else -flips
        if visited < 64:
            prefix_trace = (
                (prefix_trace * 131) + flips * weight + perm1[s1]
            ) & 0x3FFFFFFFFFFFFFFF
        visited += 1
        while True:
            if r == n:
                return (checksum, prefix_trace, max_flips)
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
            acc += (i + bias) * 5 + 257
        else:
            acc ^= i + bias
    return acc


def _cold_ref_eval(n: int, bias: int, addend: int) -> int:
    acc = 0
    for i in range(n):
        if (i & 3) == 0:
            acc += (i + bias) * 5 + addend
        else:
            acc ^= i + bias
    return acc



# ----------------------------------------------------------------------------
# 4. Pure-Python SMF Format-1 MIDI Roundtrip (4-attr plain heap objects)
# ----------------------------------------------------------------------------
class MidiNote:
    def __init__(self, velocity: int, pitch: int, start: int, end: int) -> None:
        self.velocity = velocity
        self.pitch = pitch
        self.start = start
        self.end = end


class MidiControl:
    def __init__(self, time: int, number: int, value: int) -> None:
        self.time = time
        self.number = number
        self.value = value


class MidiTempo:
    def __init__(self, time: int, tempo: float) -> None:
        self.time = time
        self.tempo = tempo


class MidiPitchBend:
    def __init__(self, time: int, value: int) -> None:
        self.time = time
        self.value = value


def _append_vlq(buf: bytearray, delta: int) -> None:
    if delta < 0x80:
        buf.append(delta)
    elif delta < 0x4000:
        buf.append(((delta >> 7) & 0x7F) | 0x80)
        buf.append(delta & 0x7F)
    elif delta < 0x200000:
        buf.append(((delta >> 14) & 0x7F) | 0x80)
        buf.append(((delta >> 7) & 0x7F) | 0x80)
        buf.append(delta & 0x7F)
    else:
        buf.append(((delta >> 21) & 0x7F) | 0x80)
        buf.append(((delta >> 14) & 0x7F) | 0x80)
        buf.append(((delta >> 7) & 0x7F) | 0x80)
        buf.append(delta & 0x7F)


def _build_synthetic_smf(seed: int) -> bytes:
    """Deterministically generate a multi-track SMF Format-1 stream (3,060 notes)."""
    rng = random.Random(0x56313601 + int(seed))
    tpq = 480
    n_inst_tracks = 3
    out = bytearray()
    out.extend(b"MThd")
    out.extend(struct.pack(">IHHH", 6, 1, n_inst_tracks + 1, tpq))

    # Track 0: conductor track with 12 tempo changes (Meta 0x51)
    t0 = bytearray()
    prev_t = 0
    for idx in range(12):
        tk = 0 if idx == 0 else prev_t + 2_400 + rng.randrange(0, 1_200)
        _append_vlq(t0, tk - prev_t)
        prev_t = tk
        mpq = 380_000 + rng.randrange(0, 320_000)
        t0.extend((0xFF, 0x51, 0x03, (mpq >> 16) & 0xFF, (mpq >> 8) & 0xFF, mpq & 0xFF))
    t0.extend(b"\x00\xff\x2f\x00")
    out.extend(b"MTrk")
    out.extend(struct.pack(">I", len(t0)))
    out.extend(t0)

    # Tracks 1..3: dense piano chords, CC64 sustain pedal, pitch bends, Running Status
    chord_shapes = (
        (0, 4, 7, 12),
        (0, 3, 7, 10),
        (0, 5, 9, 12),
        (0, 4, 7, 11),
        (0, 2, 7, 12),
    )
    for ch in range(n_inst_tracks):
        raw_events: list[tuple[int, int, int, int, int]] = []
        base_pitch = 48 + ch * 12
        cur_tick = 0
        for step in range(255):
            chord = chord_shapes[(step + ch + rng.randrange(5)) % len(chord_shapes)]
            root = base_pitch + rng.randrange(0, 12)
            dur = 120 + rng.randrange(1, 5) * 60
            if (step & 1) == 0:
                raw_events.append((cur_tick, 1, 0xB0 | ch, 64, 127))
                raw_events.append((cur_tick + dur - 15, 1, 0xB0 | ch, 64, 0))
            if (step % 5) == 0:
                raw_events.append((cur_tick + 30, 1, 0xB0 | ch, 11, 70 + rng.randrange(55)))
            if (step & 1) == 1:
                pb = 8192 + rng.randrange(-2048, 2049)
                raw_events.append((cur_tick + 20, 2, 0xE0 | ch, pb & 0x7F, (pb >> 7) & 0x7F))
            for iv in chord:
                p = min(120, root + iv)
                vel = 48 + rng.randrange(76)
                raw_events.append((cur_tick, 3, 0x90 | ch, p, vel))
                if (step & 1) == 0:
                    raw_events.append((cur_tick + dur, 0, 0x90 | ch, p, 0))
                else:
                    raw_events.append((cur_tick + dur, 0, 0x80 | ch, p, 0))
            cur_tick += 120 + rng.randrange(0, 3) * 30

        raw_events.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))
        trk = bytearray()
        prev_tick = 0
        prev_status = -1
        for tk, _prio, st, d1, d2 in raw_events:
            _append_vlq(trk, tk - prev_tick)
            prev_tick = tk
            if st != prev_status:
                trk.append(st)
                prev_status = st
            trk.append(d1)
            trk.append(d2)
        trk.extend(b"\x00\xff\x2f\x00")
        out.extend(b"MTrk")
        out.extend(struct.pack(">I", len(trk)))
        out.extend(trk)

    return bytes(out)


def _patch_smf_mpq(base_smf: bytes, seq: int) -> bytes:
    """Patch Track-0 initial Meta 0x51 tempo MPQ without changing byte length or note count."""
    if seq == 0:
        return base_smf
    if base_smf[23:26] != b"\xff\x51\x03":
        raise ValueError("Unexpected SMF Track-0 initial tempo header layout")
    base_mpq = (base_smf[26] << 16) | (base_smf[27] << 8) | base_smf[28]
    new_mpq = 250_000 + ((base_mpq - 250_000 + seq * 131) % 599_999)
    buf = bytearray(base_smf)
    buf[26] = (new_mpq >> 16) & 0xFF
    buf[27] = (new_mpq >> 8) & 0xFF
    buf[28] = new_mpq & 0xFF
    return bytes(buf)


def run_midi_smf_roundtrip(data: bytes) -> tuple[bytes, int, int, float]:
    """Pure-Python SMF Format-1 parse -> plain heap objects -> tempo/sort -> serialize."""
    total_len = len(data)
    if total_len < 14 or data[0:4] != b"MThd":
        return (b"", 0, 0, 0.0)
    hlen = (data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7]
    fmt = (data[8] << 8) | data[9]
    ntracks = (data[10] << 8) | data[11]
    tpq = (data[12] << 8) | data[13]
    if hlen < 6 or tpq == 0 or 8 + hlen > total_len:
        return (b"", 0, 0, 0.0)
    pos = 8 + hlen

    tempos: list[MidiTempo] = []
    tracks: list[tuple[int, list[MidiNote], list[MidiControl], list[MidiPitchBend]]] = []

    for t_idx in range(ntracks):
        if pos + 8 > total_len or data[pos : pos + 4] != b"MTrk":
            break
        trk_len = (
            (data[pos + 4] << 24)
            | (data[pos + 5] << 16)
            | (data[pos + 6] << 8)
            | data[pos + 7]
        )
        pos += 8
        end_pos = pos + trk_len
        if end_pos > total_len:
            end_pos = total_len

        tick = 0
        running_status = 0
        track_ch = -1
        active: dict[tuple[int, int], list[tuple[int, int]]] = {}
        notes: list[MidiNote] = []
        controls: list[MidiControl] = []
        bends: list[MidiPitchBend] = []

        while pos < end_pos:
            delta = 0
            while pos < end_pos:
                b = data[pos]
                pos += 1
                delta = (delta << 7) | (b & 0x7F)
                if (b & 0x80) == 0:
                    break
            tick += delta
            if pos >= end_pos:
                break

            st = data[pos]
            if st < 0x80:
                st = running_status
            else:
                pos += 1
                if st < 0xF0:
                    running_status = st

            if st == 0xFF:
                if pos >= end_pos:
                    break
                mtype = data[pos]
                pos += 1
                mlen = 0
                while pos < end_pos:
                    b = data[pos]
                    pos += 1
                    mlen = (mlen << 7) | (b & 0x7F)
                    if (b & 0x80) == 0:
                        break
                if mtype == 0x51 and mlen == 3 and pos + 3 <= end_pos:
                    mpq = (data[pos] << 16) | (data[pos + 1] << 8) | data[pos + 2]
                    if mpq > 0:
                        tempos.append(MidiTempo(tick, 60_000_000.0 / mpq))
                pos += mlen
                if pos > end_pos:
                    pos = end_pos
                if mtype == 0x2F:
                    break
            elif st == 0xF0 or st == 0xF7:
                slen = 0
                while pos < end_pos:
                    b = data[pos]
                    pos += 1
                    slen = (slen << 7) | (b & 0x7F)
                    if (b & 0x80) == 0:
                        break
                pos += slen
                if pos > end_pos:
                    pos = end_pos
            else:
                msg = st & 0xF0
                ch = st & 0x0F
                if track_ch < 0:
                    track_ch = ch
                if msg == 0x90:
                    if pos + 2 > end_pos:
                        break
                    pitch = data[pos]
                    vel = data[pos + 1]
                    pos += 2
                    key = (ch, pitch)
                    if vel > 0:
                        stk = active.get(key)
                        if stk is None:
                            active[key] = [(tick, vel)]
                        else:
                            stk.append((tick, vel))
                    else:
                        stk = active.get(key)
                        if stk:
                            s_tick, s_vel = stk.pop()
                            notes.append(MidiNote(s_vel, pitch, s_tick, tick))
                elif msg == 0x80:
                    if pos + 2 > end_pos:
                        break
                    pitch = data[pos]
                    pos += 2
                    stk = active.get((ch, pitch))
                    if stk:
                        s_tick, s_vel = stk.pop()
                        notes.append(MidiNote(s_vel, pitch, s_tick, tick))
                elif msg == 0xB0:
                    if pos + 2 > end_pos:
                        break
                    num = data[pos]
                    val = data[pos + 1]
                    pos += 2
                    controls.append(MidiControl(tick, num, val))
                elif msg == 0xE0:
                    if pos + 2 > end_pos:
                        break
                    lsb = data[pos]
                    msb = data[pos + 1]
                    pos += 2
                    bends.append(MidiPitchBend(tick, ((msb << 7) | lsb) - 8192))
                elif msg == 0xC0 or msg == 0xD0:
                    pos += 1
                else:
                    pos += 2
        pos = end_pos
        if t_idx > 0:
            tracks.append((0 if track_ch < 0 else track_ch, notes, controls, bends))

    if not tempos:
        tempos.append(MidiTempo(0, 120.0))
    tempos.sort(key=lambda t: t.time)

    n_segs = len(tempos)
    seg_ticks = [t.time for t in tempos]
    tpq_f = float(tpq)
    seg_spt = [60.0 / (t.tempo * tpq_f) for t in tempos]
    seg_secs = [0.0] * n_segs
    for k in range(1, n_segs):
        seg_secs[k] = seg_secs[k - 1] + (seg_ticks[k] - seg_ticks[k - 1]) * seg_spt[k - 1]

    out = bytearray()
    out.extend(b"MThd")
    out.extend(struct.pack(">IHHH", 6, fmt, len(tracks) + 1, tpq))

    # Track 0: tempo track
    trk_buf = bytearray()
    prev_tempo_tick = 0
    for t in tempos:
        delta = t.time - prev_tempo_tick
        prev_tempo_tick = t.time
        if delta < 0x80:
            trk_buf.append(delta)
        elif delta < 0x4000:
            trk_buf.append(((delta >> 7) & 0x7F) | 0x80)
            trk_buf.append(delta & 0x7F)
        elif delta < 0x200000:
            trk_buf.append(((delta >> 14) & 0x7F) | 0x80)
            trk_buf.append(((delta >> 7) & 0x7F) | 0x80)
            trk_buf.append(delta & 0x7F)
        else:
            trk_buf.append(((delta >> 21) & 0x7F) | 0x80)
            trk_buf.append(((delta >> 14) & 0x7F) | 0x80)
            trk_buf.append(((delta >> 7) & 0x7F) | 0x80)
            trk_buf.append(delta & 0x7F)
        mpq = int(60_000_000.0 / t.tempo + 0.5)
        trk_buf.append(0xFF)
        trk_buf.append(0x51)
        trk_buf.append(0x03)
        trk_buf.append((mpq >> 16) & 0xFF)
        trk_buf.append((mpq >> 8) & 0xFF)
        trk_buf.append(mpq & 0xFF)
    trk_buf.extend(b"\x00\xff\x2f\x00")
    out.extend(b"MTrk")
    out.extend(struct.pack(">I", len(trk_buf)))
    out.extend(trk_buf)

    total_notes = 0
    note_hash = 0
    total_dur_sec = 0.0

    for ch, notes, controls, bends in tracks:
        notes.sort(key=lambda n: (n.start, n.pitch, n.end, n.velocity))

        seg_idx = 0
        for n in notes:
            st_t = n.start
            en_t = n.end
            while seg_idx + 1 < n_segs and seg_ticks[seg_idx + 1] <= st_t:
                seg_idx += 1
            start_sec = seg_secs[seg_idx] + (st_t - seg_ticks[seg_idx]) * seg_spt[seg_idx]
            e_idx = seg_idx
            while e_idx + 1 < n_segs and seg_ticks[e_idx + 1] <= en_t:
                e_idx += 1
            end_sec = seg_secs[e_idx] + (en_t - seg_ticks[e_idx]) * seg_spt[e_idx]
            total_dur_sec += end_sec - start_sec
            term = st_t ^ (en_t << 1) ^ (n.pitch << 8) ^ n.velocity
            note_hash = (note_hash * 1315423911 + term) & 0xFFFFFFFFFFFFFFFF
            total_notes += 1

        st_on = 0x90 | ch
        st_off = 0x80 | ch
        st_cc = 0xB0 | ch
        st_pb = 0xE0 | ch
        events: list[tuple[int, int, int, int]] = []
        ev_append = events.append
        for n in notes:
            ev_append((n.start, 3, (n.pitch << 8) | n.velocity, st_on))
            ev_append((n.end, 0, n.pitch << 8, st_off))
        for c in controls:
            ev_append((c.time, 1, (c.number << 8) | c.value, st_cc))
        for pb in bends:
            raw = pb.value + 8192
            ev_append((pb.time, 2, ((raw & 0x7F) << 8) | ((raw >> 7) & 0x7F), st_pb))

        events.sort()

        trk_buf = bytearray()
        trk_append = trk_buf.append
        prev_tick = 0
        prev_status = -1
        for ev_tick, _prio, d, st in events:
            delta = ev_tick - prev_tick
            prev_tick = ev_tick
            if delta < 0x80:
                trk_append(delta)
            elif delta < 0x4000:
                trk_append(((delta >> 7) & 0x7F) | 0x80)
                trk_append(delta & 0x7F)
            elif delta < 0x200000:
                trk_append(((delta >> 14) & 0x7F) | 0x80)
                trk_append(((delta >> 7) & 0x7F) | 0x80)
                trk_append(delta & 0x7F)
            else:
                trk_append(((delta >> 21) & 0x7F) | 0x80)
                trk_append(((delta >> 14) & 0x7F) | 0x80)
                trk_append(((delta >> 7) & 0x7F) | 0x80)
                trk_append(delta & 0x7F)
            if st != prev_status:
                trk_append(st)
                prev_status = st
            trk_append((d >> 8) & 0xFF)
            trk_append(d & 0xFF)
        trk_buf.extend(b"\x00\xff\x2f\x00")

        out.extend(b"MTrk")
        out.extend(struct.pack(">I", len(trk_buf)))
        out.extend(trk_buf)

    return (bytes(out), total_notes, note_hash, total_dur_sec)


# ----------------------------------------------------------------------------
# 5. Dense Local + Module Dict Churn (Event Grouping & Sliding-Window Eviction)
# ----------------------------------------------------------------------------
_MODULE_CHANNEL_WEIGHTS: dict[int, int] = {ch: ((ch * 7 + 3) & 15) + 1 for ch in range(16)}
_MODULE_CC_BIAS: dict[int, int] = {64: 17, 11: 11, 7: 7, 1: 5, 10: 3}
_MODULE_BAR_SUMMARY: dict[int, int] = {}


def _build_dict_event_stream(seed: int) -> list[tuple[int, int, int, int, int]]:
    """Build deterministic musical/event records: (tick, channel, kind, key_id, value)."""
    rng = random.Random(0x56313602 + int(seed))
    stream: list[tuple[int, int, int, int, int]] = []
    open_notes: list[tuple[int, int]] = []
    tick = 0
    for step in range(4_500):
        ch = step & 7
        pitch = 36 + ((step * 7 + rng.randrange(0, 17)) % 60)
        vel = 40 + rng.randrange(0, 88)
        stream.append((tick, ch, 1, pitch, vel))
        open_notes.append((ch, pitch))
        if (step & 3) == 0:
            cc = (64, 11, 7, 1, 10)[rng.randrange(5)]
            stream.append((tick + 5, ch, 2, cc, rng.randrange(0, 128)))
        if len(open_notes) > 12:
            och, op = open_notes.pop(0)
            stream.append((tick + 40, och, 0, op, 0))
        tick += 15 + (step & 7) * 5
    while open_notes:
        och, op = open_notes.pop()
        stream.append((tick + 40, och, 0, op, 0))
        tick += 5
    return stream


_INSTR_SECTIONS: tuple[str, ...] = ("woodwind", "brass", "strings", "perc")


def run_dict_event_group(
    events: list[tuple[int, int, int, int, int]],
    seq_bias: int = 0,
) -> tuple[int, int, int]:
    """Group and aggregate events across heterogeneous local dicts and module dicts."""
    active: dict[tuple[int, int], int] = {}
    grouped: dict[tuple[str, int], int] = {}
    section_totals: dict[str, int] = {name: 0 for name in _INSTR_SECTIONS}
    window: dict[tuple[int, int], int] = {}
    _MODULE_BAR_SUMMARY.clear()

    evicted_acc = 0
    last_bar = 0
    vel_shift = seq_bias & 15
    epoch_bonus = seq_bias >> 4
    for tick, ch, kind, key_id, val in events:
        ch_w = _MODULE_CHANNEL_WEIGHTS[ch]
        sec = _INSTR_SECTIONS[ch & 3]
        bar = tick >> 9
        if kind == 1:
            nkey = (ch, key_id)
            v_eff = (val + vel_shift) & 0xFF
            active[nkey] = (tick << 8) | v_eff
            wkey = (ch, bar)
            prev = window.get(wkey)
            gain = v_eff * ch_w + epoch_bonus
            if prev is None:
                window[wkey] = gain
            else:
                window[wkey] = prev + gain
            section_totals[sec] = section_totals[sec] + gain
        elif kind == 0:
            nkey = (ch, key_id)
            packed = active.pop(nkey, -1)
            if packed >= 0:
                start_tick = packed >> 8
                start_vel = packed & 0xFF
                dur = tick - start_tick
                gkey = (sec, (ch << 4) | (key_id % 12))
                grouped[gkey] = grouped.get(gkey, 0) + dur * start_vel * ch_w
        else:
            bias = _MODULE_CC_BIAS.get(key_id, 1)
            gkey = (sec, (ch << 4) | (key_id & 7))
            grouped[gkey] = grouped.get(gkey, 0) + (val + bias + vel_shift) * ch_w

        if bar > last_bar:
            old_bar = bar - 4
            if old_bar >= 0:
                bar_total = 0
                for c_idx in range(8):
                    ekey = (c_idx, old_bar)
                    if ekey in window:
                        bar_total += window[ekey]
                        del window[ekey]
                if bar_total:
                    _MODULE_BAR_SUMMARY[old_bar] = bar_total
                    evicted_acc = (evicted_acc * 31 + bar_total) & 0xFFFFFFFFFFFFFFFF
            last_bar = bar

    acc = evicted_acc
    for (sec, slot_id), total in grouped.items():
        sec_tag = len(sec) * 97 + ord(sec[0])
        term = (total + sec_tag * 131 + slot_id * 17) & 0xFFFFFFFFFFFFFFFF
        acc = (acc ^ term) & 0xFFFFFFFFFFFFFFFF
    for (ch, b_idx), total in window.items():
        acc = (acc + ((total * (ch + 1)) ^ (b_idx * 257))) & 0xFFFFFFFFFFFFFFFF
    for b_idx, total in _MODULE_BAR_SUMMARY.items():
        acc = (acc + (total ^ (b_idx * 97))) & 0xFFFFFFFFFFFFFFFF
    for sec_name, sec_sum in section_totals.items():
        acc = (acc ^ ((sec_sum + ord(sec_name[-1]) * 53) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
    final_acc = (acc ^ (len(active) << 3) ^ (len(grouped) << 11)) & 0xFFFFFFFFFFFFFFFF
    return (final_acc, len(grouped), section_totals["strings"])


# ----------------------------------------------------------------------------
# 6. Narrow-Int Piano-Roll Rasterization + Arrow Validity Bitmap RMW
# ----------------------------------------------------------------------------
def run_pianoroll_arrow_rmw(
    starts: array.array,
    ends: array.array,
    pitches: array.array,
    velocities: array.array,
    note_valid: array.array,
    frame_valid: array.array,
    roll_vel: array.array,
    roll_acc: array.array,
    zero_u8: bytes,
    zero_i16: array.array,
    note_offset: int,
    n_notes: int,
    n_pitches: int,
    stride: int,
    frame_offset: int,
    active_frames: int,
) -> int:
    memoryview(roll_vel)[:] = zero_u8
    memoryview(roll_acc)[:] = zero_i16

    for i in range(n_notes):
        idx_n = note_offset + i
        if (note_valid[idx_n >> 3] >> (idx_n & 7)) & 1:
            s = starts[idx_n]
            e = ends[idx_n]
            p = pitches[idx_n]
            v = velocities[idx_n]
            row = p * stride
            for t in range(s, e):
                cell = row + t
                if v > roll_vel[cell]:
                    roll_vel[cell] = v
                cur = roll_acc[cell] + v
                roll_acc[cell] = cur if cur < 32000 else 32000

    chk = 0
    end_frame = frame_offset + active_frames
    for p in range(n_pitches):
        row = p * stride
        w = (p & 15) + 1
        for t in range(frame_offset, end_frame):
            if (frame_valid[t >> 3] >> (t & 7)) & 1:
                cell = row + t
                nv = (roll_acc[cell] + roll_vel[cell]) >> 1
                roll_acc[cell] = nv
                chk += nv * w
    return chk


# ----------------------------------------------------------------------------
# 7. C-Extension Boundary Mix + Rare ~0.5% Cold-Exit MetaMessage (Serial & t4)
# ----------------------------------------------------------------------------
class ChannelFrame:
    def __init__(self, tick: int, channel: int, pitch: int, velocity: int) -> None:
        self.tick = tick
        self.channel = channel
        self.pitch = pitch
        self.velocity = velocity


class MetaMessage:
    def __init__(self, kind: int, tick: int, payload: int) -> None:
        self.kind = kind
        self.tick = tick
        self.payload = payload

    def fold(self, acc: int) -> int:
        return ((acc ^ (self.kind * 131)) + self.tick + self.payload) & 0x7FFFFFFF


def _run_interop_chunk(
    events: list,
    weights: array.array,
    mv: memoryview,
    seed_bias: int,
) -> int:
    acc = seed_bias & 0x7FFFFFFF
    meta_hits = 0
    c_mix = _bench_ref.c_boundary_mix_window
    n = len(events)
    for i in range(n):
        ev = events[i]
        if isinstance(ev, MetaMessage):
            acc = ev.fold(acc)
            meta_hits += 1
        else:
            v = (ev.tick + ev.pitch * 3 + ev.velocity * 5 + ev.channel) & 0xFFFFFF
            acc = (acc + v + mv[i]) & 0x7FFFFFFF
            if (i & 15) == 15:
                acc = c_mix(weights, i - 15, 16, acc) & 0x7FFFFFFF
    return ((acc << 12) ^ meta_hits) & 0x7FFFFFFFFFFFFFFF



# ----------------------------------------------------------------------------
# Kernel Wrappers Speaking benchkit.ipc.v1 (Monotonic Unseen Inputs + Oracle)
# ----------------------------------------------------------------------------
class CallableKernel:
    def __init__(self, col: str, fn_seq, warmup_runs: int = 3) -> None:
        self.mode = col.split("/", 1)[0]
        self.fn_seq = fn_seq
        v16.disable()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for w_idx in range(warmup_runs):
                self.fn_seq(-(warmup_runs - w_idx))
        live0 = self.fn_seq(0)
        with v16.disabled():
            ref0 = self.fn_seq(0)
        if not _strict_val_eq(live0, ref0):
            raise RuntimeError(f"Initial live canary mismatch: {live0!r} != {ref0!r}")
        self.canonical_digest = _hex_digest(_typed_canonical(live0))
        self.seq_cursor = 1
        self.seq_base = 1
        self.batch_outs: list = []

    def restore(self, batch: int) -> None:
        self.seq_base = self.seq_cursor
        self.seq_cursor += batch
        self.batch_outs = [None] * batch

    def run_batch(self, batch: int) -> None:
        fn = self.fn_seq
        base = self.seq_base
        outs = self.batch_outs
        for idx in range(batch):
            outs[idx] = fn(base + idx)

    def verify(self, batch: int) -> benchkit.VerifyResult:
        for idx in _pick_audit_indices(batch):
            seq = self.seq_base + idx
            got = self.batch_outs[idx]
            with v16.disabled():
                exp = self.fn_seq(seq)
            if not _strict_val_eq(got, exp):
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"Oracle mismatch at seq={seq}: {got!r} != {exp!r}",
                )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=self.canonical_digest, aux=aux)


class JacobiKernel:
    N = 40
    STEPS = 6

    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        self.base_bias = (seed % 23) * 0.125
        v16.disable()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for seq in (-3, -2, -1):
                wa, wb = _make_jacobi_pair(self.N, *self._biases(seq))
                run_jacobi_2d_inplace(wa, wb, self.STEPS)
        la0, lb0 = _make_jacobi_pair(self.N, *self._biases(0))
        run_jacobi_2d_inplace(la0, lb0, self.STEPS)
        live_fold0 = _fold_jacobi_caller_grids(la0, lb0)
        with v16.disabled():
            ra0, rb0 = _make_jacobi_pair(self.N, *self._biases(0))
            run_jacobi_2d_inplace(ra0, rb0, self.STEPS)
            ref_fold0 = _fold_jacobi_caller_grids(ra0, rb0)
        if not _strict_val_eq(live_fold0, ref_fold0):
            raise RuntimeError(f"Jacobi initial canary mismatch: {live_fold0!r} != {ref_fold0!r}")
        self.canonical_digest = _hex_digest(_typed_canonical(live_fold0))
        self.seq_cursor = 1
        self.seq_base = 1
        self.grid_pairs: list[tuple[list[list[float]], list[list[float]]]] = []

    def _biases(self, seq: int) -> tuple[float, float]:
        return (
            self.base_bias + seq * 0.03125,
            self.base_bias * 0.5 + seq * 0.015625,
        )

    def restore(self, batch: int) -> None:
        self.seq_base = self.seq_cursor
        self.seq_cursor += batch
        self.grid_pairs = [
            _make_jacobi_pair(self.N, *self._biases(self.seq_base + b))
            for b in range(batch)
        ]

    def run_batch(self, batch: int) -> None:
        steps = self.STEPS
        for ga, gb in self.grid_pairs:
            run_jacobi_2d_inplace(ga, gb, steps)

    def verify(self, batch: int) -> benchkit.VerifyResult:
        for idx in _pick_audit_indices(batch):
            seq = self.seq_base + idx
            ga, gb = self.grid_pairs[idx]
            got_fold = _fold_jacobi_caller_grids(ga, gb)
            with v16.disabled():
                ra, rb = _make_jacobi_pair(self.N, *self._biases(seq))
                run_jacobi_2d_inplace(ra, rb, self.STEPS)
                exp_fold = _fold_jacobi_caller_grids(ra, rb)
            if not _strict_val_eq(got_fold, exp_fold):
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"jacobi caller-grid mismatch at seq={seq}: {got_fold!r} != {exp_fold!r}",
                )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=self.canonical_digest, aux=aux)


class DotBufferKernel:
    N = 80_000
    EXTRA = 65_537

    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        total = self.N + self.EXTRA
        bias = (seed % 89) / 89.0
        self.pool_a = array.array(
            "d", [(((i % 97) - 48) / 97.0 + bias) for i in range(total)]
        )
        self.pool_b = array.array(
            "d", [(((i % 53) - 26) / 53.0) for i in range(total)]
        )
        self.mv_a = memoryview(self.pool_a)
        self.mv_b = memoryview(self.pool_b)
        v16.disable()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for seq in (-4, -3, -2, -1):
                sa, sb = self._window(seq)
                dot_buf(sa, sb)
        sa0, sb0 = self._window(0)
        live0 = (
            _bench_ref.dot_f64_scalar(sa0, sb0)
            if self.mode == "cpp-o3"
            else dot_buf(sa0, sb0)
        )
        with v16.disabled():
            ref0 = dot_buf(sa0, sb0)
        if not _strict_val_eq(live0, ref0):
            raise RuntimeError(
                f"dot_buf initial canary mismatch: {live0!r} != {ref0!r}"
            )
        self.canonical_digest = _hex_digest(_typed_canonical(live0))
        self.seq_cursor = 1
        self.seq_base = 1
        self.slices_a: list[memoryview] = []
        self.slices_b: list[memoryview] = []
        self.batch_outs: list = []

    def _window(self, seq: int) -> tuple[memoryview, memoryview]:
        off = ((seq + 16) * 131) % self.EXTRA
        return (self.mv_a[off : off + self.N], self.mv_b[off : off + self.N])

    def restore(self, batch: int) -> None:
        self.seq_base = self.seq_cursor
        self.seq_cursor += batch
        sa_list: list[memoryview] = []
        sb_list: list[memoryview] = []
        for b in range(batch):
            sa, sb = self._window(self.seq_base + b)
            sa_list.append(sa)
            sb_list.append(sb)
        self.slices_a = sa_list
        self.slices_b = sb_list
        self.batch_outs = [None] * batch

    def run_batch(self, batch: int) -> None:
        sa_list = self.slices_a
        sb_list = self.slices_b
        outs = self.batch_outs
        if self.mode == "cpp-o3":
            fn = _bench_ref.dot_f64_scalar
            for idx in range(batch):
                outs[idx] = fn(sa_list[idx], sb_list[idx])
        else:
            for idx in range(batch):
                outs[idx] = dot_buf(sa_list[idx], sb_list[idx])

    def verify(self, batch: int) -> benchkit.VerifyResult:
        for idx in _pick_audit_indices(batch):
            seq = self.seq_base + idx
            got = self.batch_outs[idx]
            with v16.disabled():
                exp = dot_buf(self.slices_a[idx], self.slices_b[idx])
            if not _strict_val_eq(got, exp):
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=(
                        f"dot bit-exact mismatch at seq={seq}: "
                        f"{_typed_canonical(got)} != {_typed_canonical(exp)}"
                    ),
                )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=self.canonical_digest, aux=aux)


class SortKernel:
    N = 15_000

    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        rng = random.Random(20261206 + int(seed))
        pairs: list[tuple[float, float, int]] = []
        for idx in range(self.N):
            if idx >= 5 and (idx % 5) == 0:
                prev_s, prev_b, _ = pairs[idx - 5]
                pairs.append((prev_s, prev_b, idx))
            else:
                s = round(rng.uniform(-1000.0, 1000.0), 3)
                b = round(rng.uniform(-50.0, 50.0), 3)
                pairs.append((s, b, idx))

        master: list = []
        for s, b, t in pairs:
            kind = t % 3
            if kind == 0:
                master.append(SlottedOrder(s, b, t))
            elif kind == 1:
                master.append(PriorityOrder(s, b, t, t & 7))
            else:
                master.append(PlainOrder(s, b, t, "ord"))
        self.master = master
        self.cpp_batch = (
            _bench_ref.OrderBatch(pairs, 1) if self.mode == "cpp-o3" else None
        )
        self.work_lists: list[list] = []

        v16.disable()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=3)
            for w in range(6):
                sort_slotted(list(self.master[w * 16 : w * 16 + 256]))

        if self.cpp_batch is not None:
            self.cpp_batch.reset_epoch(1, 0)
            self.cpp_batch.sort_all()
            live0 = tuple(self.cpp_batch.summary_tags_at(0))
        else:
            lst0 = self._make_work_list(0)
            sort_slotted(lst0)
            live0 = self._summarize_list(lst0)

        with v16.disabled():
            ref0_lst = self._make_work_list(0)
            ref0_lst.sort(key=lambda o: o.score * 0.8 + o.bonus)
            ref0 = self._summarize_list(ref0_lst)
        if not _strict_val_eq(live0, ref0):
            raise RuntimeError(f"sort initial canary mismatch: {live0!r} != {ref0!r}")
        self.canonical_digest = _hex_digest(_typed_canonical(live0))
        self.seq_cursor = 1
        self.seq_base = 1

    def _make_work_list(self, seq: int) -> list:
        lst = list(self.master)
        if seq > 0:
            slot = (seq * 131) % self.N
            delta = float(((seq * 17) % 97) + 1) * 0.125
            orig = lst[slot]
            lst[slot] = _clone_order_item(orig, orig.bonus + delta)
        return lst

    def _summarize_list(self, lst: list) -> tuple[int, int, int, int]:
        return (
            lst[0].tag,
            lst[self.N // 2].tag,
            lst[-1].tag,
            _fold_order_tags(lst),
        )

    def restore(self, batch: int) -> None:
        self.seq_base = self.seq_cursor
        self.seq_cursor += batch
        if self.cpp_batch is not None:
            self.cpp_batch.reset_epoch(batch, self.seq_base)
        else:
            self.work_lists = [
                self._make_work_list(self.seq_base + b) for b in range(batch)
            ]

    def run_batch(self, batch: int) -> None:
        if self.cpp_batch is not None:
            self.cpp_batch.sort_all()
        else:
            for lst in self.work_lists:
                sort_slotted(lst)

    def verify(self, batch: int) -> benchkit.VerifyResult:
        for idx in _pick_audit_indices(batch):
            seq = self.seq_base + idx
            if self.cpp_batch is not None:
                got = tuple(self.cpp_batch.summary_tags_at(idx))
            else:
                got = self._summarize_list(self.work_lists[idx])
            with v16.disabled():
                ref_lst = self._make_work_list(seq)
                ref_lst.sort(key=lambda o: o.score * 0.8 + o.bonus)
                exp = self._summarize_list(ref_lst)
            if not _strict_val_eq(got, exp):
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"sort mismatch at seq={seq}: {got!r} != {exp!r}",
                )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=self.canonical_digest, aux=aux)


class ColdCompileKernel:
    """Forces distinct bytecode + co_consts analysis, SSA, RegAlloc & codegen per call."""

    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        self.bias = int((seed % 997) + 3)
        self.seed_mod = int(seed % 97)
        self.n = 4_000
        v16.disable()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=1)
        fn0 = self._build_fn(0)
        fn0(16, self.bias)
        fn0(16, self.bias)
        live0 = fn0(self.n, self.bias)
        ref0 = _cold_ref_eval(self.n, self.bias, self._addend(0))
        if not _strict_val_eq(live0, ref0):
            raise RuntimeError(
                f"cold compile initial canary mismatch: {live0!r} != {ref0!r}"
            )
        self.canonical_digest = _hex_digest(_typed_canonical(live0))
        self.seq_cursor = 1
        self.seq_base = 1
        self.fresh_fns: list = []
        self.results: list = []
        self.compiled_before = 0
        self.native_before = 0
        self.bailouts_before = 0

    def _addend(self, seq: int) -> int:
        return 257 + self.seed_mod * 65537 + seq * 13

    def _build_fn(self, seq: int):
        code = _cold_template.__code__
        addend = self._addend(seq)
        patched_consts = tuple(
            (addend if (type(c) is int and c == 257) else c) for c in code.co_consts
        )
        name = f"_cold_{seq}"
        fn = types.FunctionType(
            code.replace(co_name=name, co_consts=patched_consts),
            globals(),
            name,
            None,
            None,
        )
        fn.__annotations__ = {"n": int, "bias": int, "return": int}
        return fn

    def restore(self, batch: int) -> None:
        self.seq_base = self.seq_cursor
        self.seq_cursor += batch
        if self.mode == "v16":
            st = v16.stats()
            self.compiled_before = int(st.get("compiled_functions", 0))
            self.native_before = int(st.get("native_calls", 0))
            self.bailouts_before = int(st.get("bailouts", 0))
        self.fresh_fns = [self._build_fn(self.seq_base + idx) for idx in range(batch)]
        self.results = [None] * batch

    def run_batch(self, batch: int) -> None:
        n, b = self.n, self.bias
        out = self.results
        for idx, fn in enumerate(self.fresh_fns):
            fn(16, b)
            fn(16, b)
            out[idx] = fn(n, b)

    def verify(self, batch: int) -> benchkit.VerifyResult:
        for idx in range(batch):
            seq = self.seq_base + idx
            exp = _cold_ref_eval(self.n, self.bias, self._addend(seq))
            got = self.results[idx]
            if not _strict_val_eq(got, exp):
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"cold compile mismatch at seq={seq}: {got!r} != {exp!r}",
                )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            compiled_now = int(st.get("compiled_functions", 0))
            native_now = int(st.get("native_calls", 0))
            bailouts_now = int(st.get("bailouts", 0))
            compiled_delta = compiled_now - self.compiled_before
            native_delta = native_now - self.native_before
            bailout_delta = bailouts_now - self.bailouts_before
            if compiled_delta < batch:
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"cold gate compiled only {compiled_delta} of {batch} distinct functions",
                )
            if native_delta < batch:
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"cold gate executed only {native_delta} native calls for batch={batch}",
                )
            if bailout_delta != 0:
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"cold gate incurred {bailout_delta} unexpected bailouts",
                )
            aux["compiled_fns"] = float(compiled_now)
            aux["bailouts"] = float(bailouts_now)
        return benchkit.VerifyResult(ok=True, digest=self.canonical_digest, aux=aux)


class MidiSmfRoundtripKernel:
    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        self.base_smf = _build_synthetic_smf(seed)
        v16.disable()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for seq in (-3, -2, -1):
                run_midi_smf_roundtrip(_patch_smf_mpq(self.base_smf, seq))
        live0 = self._exec_one(self.base_smf)
        with v16.disabled():
            ref0 = run_midi_smf_roundtrip(self.base_smf)
        if not _strict_val_eq(live0, ref0):
            raise RuntimeError("SMF initial canary mismatch between live and reference")
        self.canonical_digest = _hex_digest(_typed_canonical(live0))
        self.seq_cursor = 1
        self.seq_base = 1
        self.smf_batches: list[bytes] = []
        self.batch_outs: list = []

    def _exec_one(self, raw: bytes) -> tuple[bytes, int, int, float]:
        if self.mode == "cpp-o3":
            out_b, notes, nhash, dsec = _bench_ref.midi_smf_roundtrip(raw)
            return (out_b, notes, nhash, dsec)
        return run_midi_smf_roundtrip(raw)

    def restore(self, batch: int) -> None:
        self.seq_base = self.seq_cursor
        self.seq_cursor += batch
        self.smf_batches = [
            _patch_smf_mpq(self.base_smf, self.seq_base + b) for b in range(batch)
        ]
        self.batch_outs = [None] * batch

    def run_batch(self, batch: int) -> None:
        inputs = self.smf_batches
        outs = self.batch_outs
        if self.mode == "cpp-o3":
            fn = _bench_ref.midi_smf_roundtrip
            for idx in range(batch):
                outs[idx] = fn(inputs[idx])
        else:
            for idx in range(batch):
                outs[idx] = run_midi_smf_roundtrip(inputs[idx])

    def verify(self, batch: int) -> benchkit.VerifyResult:
        for idx in _pick_audit_indices(batch):
            seq = self.seq_base + idx
            got = self.batch_outs[idx]
            with v16.disabled():
                exp = run_midi_smf_roundtrip(self.smf_batches[idx])
            if not _strict_val_eq(got, exp):
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"SMF roundtrip mismatch at seq={seq}",
                )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=self.canonical_digest, aux=aux)


class PianorollArrowKernel:
    N_PITCHES = 128
    STRIDE = 224
    FRAME_OFFSET = 16
    ACTIVE_FRAMES = 192
    NOTE_OFFSET = 13
    N_NOTES = 1_280
    WORK_BYTES = N_PITCHES * ACTIVE_FRAMES * 5 + N_NOTES * 6

    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        rng = random.Random(0x56313603 + int(seed))
        total_notes = self.NOTE_OFFSET + self.N_NOTES + 19
        starts = [0] * total_notes
        ends = [0] * total_notes
        pitches = [0] * total_notes
        vels = [0] * total_notes
        for i in range(total_notes):
            s = self.FRAME_OFFSET + rng.randrange(0, self.ACTIVE_FRAMES - 16)
            dur = 2 + rng.randrange(0, 18)
            e = min(s + dur, self.FRAME_OFFSET + self.ACTIVE_FRAMES)
            starts[i] = s
            ends[i] = e
            pitches[i] = 21 + rng.randrange(0, 88)
            vels[i] = 24 + rng.randrange(0, 104)

        nv_bytes = (total_notes + 7) // 8
        note_valid = [0] * nv_bytes
        for i in range(total_notes):
            if rng.randrange(0, 10) != 0:
                note_valid[i >> 3] |= 1 << (i & 7)

        fv_bytes = (self.STRIDE + 7) // 8
        frame_valid = [0] * fv_bytes
        for t in range(self.STRIDE):
            if rng.randrange(0, 8) != 0:
                frame_valid[t >> 3] |= 1 << (t & 7)

        self.starts = array.array("h", starts)
        self.ends = array.array("h", ends)
        self.pitches = array.array("B", pitches)
        self.base_velocities = array.array("B", vels)
        self.note_valid = array.array("B", note_valid)
        self.frame_valid = array.array("B", frame_valid)

        roll_len = self.N_PITCHES * self.STRIDE
        self.roll_len = roll_len
        self.roll_vel = array.array("B", [0] * roll_len)
        self.roll_acc = array.array("h", [0] * roll_len)
        self.zero_u8 = bytes(roll_len)
        self.zero_i16 = array.array("h", [0] * roll_len)

        v16.disable()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for seq in (-3, -2, -1):
                wv = self._make_vels(seq)
                run_pianoroll_arrow_rmw(
                    self.starts,
                    self.ends,
                    self.pitches,
                    wv,
                    self.note_valid,
                    self.frame_valid,
                    self.roll_vel,
                    self.roll_acc,
                    self.zero_u8,
                    self.zero_i16,
                    self.NOTE_OFFSET,
                    self.N_NOTES,
                    self.N_PITCHES,
                    self.STRIDE,
                    self.FRAME_OFFSET,
                    self.ACTIVE_FRAMES,
                )

        v0 = self._make_vels(0)
        live_chk0 = self._exec_one(v0, self.roll_vel, self.roll_acc)
        live_vel0 = memoryview(self.roll_vel).tobytes()
        live_acc0 = memoryview(self.roll_acc).tobytes()
        with v16.disabled():
            ref_rvel = array.array("B", [0] * roll_len)
            ref_racc = array.array("h", [0] * roll_len)
            ref_chk0 = run_pianoroll_arrow_rmw(
                self.starts,
                self.ends,
                self.pitches,
                v0,
                self.note_valid,
                self.frame_valid,
                ref_rvel,
                ref_racc,
                self.zero_u8,
                self.zero_i16,
                self.NOTE_OFFSET,
                self.N_NOTES,
                self.N_PITCHES,
                self.STRIDE,
                self.FRAME_OFFSET,
                self.ACTIVE_FRAMES,
            )
        if (
            not _strict_val_eq(live_chk0, ref_chk0)
            or live_vel0 != memoryview(ref_rvel).tobytes()
            or live_acc0 != memoryview(ref_racc).tobytes()
        ):
            raise RuntimeError("pianoroll initial canary mismatch")
        self.canonical_digest = hashlib.sha256(
            live_acc0 + live_vel0 + _typed_canonical(live_chk0).encode("ascii")
        ).hexdigest()[:16]
        self.seq_cursor = 1
        self.seq_base = 1
        self.vel_batches: list[array.array] = []
        self.batch_chks: list = []

    def _make_vels(self, seq: int) -> array.array:
        v = array.array("B", self.base_velocities)
        if seq != 0:
            s_pos = seq if seq > 0 else (1_000_000 - seq)
            idx0 = self.NOTE_OFFSET + ((s_pos * 131) % self.N_NOTES)
            idx1 = self.NOTE_OFFSET + ((s_pos * 997 + 17) % self.N_NOTES)
            v[idx0] = 24 + ((int(v[idx0]) - 24 + ((s_pos * 17) % 103) + 1) % 104)
            v[idx1] = 24 + ((int(v[idx1]) - 24 + ((s_pos * 29) % 103) + 1) % 104)
        return v

    def _exec_one(
        self, vels: array.array, rvel: array.array, racc: array.array
    ) -> int:
        if self.mode == "cpp-o3":
            return _bench_ref.pianoroll_arrow_rmw(
                self.starts,
                self.ends,
                self.pitches,
                vels,
                self.note_valid,
                self.frame_valid,
                rvel,
                racc,
                self.NOTE_OFFSET,
                self.N_NOTES,
                self.N_PITCHES,
                self.STRIDE,
                self.FRAME_OFFSET,
                self.ACTIVE_FRAMES,
            )
        return run_pianoroll_arrow_rmw(
            self.starts,
            self.ends,
            self.pitches,
            vels,
            self.note_valid,
            self.frame_valid,
            rvel,
            racc,
            self.zero_u8,
            self.zero_i16,
            self.NOTE_OFFSET,
            self.N_NOTES,
            self.N_PITCHES,
            self.STRIDE,
            self.FRAME_OFFSET,
            self.ACTIVE_FRAMES,
        )

    def restore(self, batch: int) -> None:
        self.seq_base = self.seq_cursor
        self.seq_cursor += batch
        self.vel_batches = [
            self._make_vels(self.seq_base + b) for b in range(batch)
        ]
        self.batch_chks = [None] * batch

    def run_batch(self, batch: int) -> None:
        v_list = self.vel_batches
        outs = self.batch_chks
        if self.mode == "cpp-o3":
            fn = _bench_ref.pianoroll_arrow_rmw
            for idx in range(batch):
                outs[idx] = fn(
                    self.starts,
                    self.ends,
                    self.pitches,
                    v_list[idx],
                    self.note_valid,
                    self.frame_valid,
                    self.roll_vel,
                    self.roll_acc,
                    self.NOTE_OFFSET,
                    self.N_NOTES,
                    self.N_PITCHES,
                    self.STRIDE,
                    self.FRAME_OFFSET,
                    self.ACTIVE_FRAMES,
                )
        else:
            for idx in range(batch):
                outs[idx] = run_pianoroll_arrow_rmw(
                    self.starts,
                    self.ends,
                    self.pitches,
                    v_list[idx],
                    self.note_valid,
                    self.frame_valid,
                    self.roll_vel,
                    self.roll_acc,
                    self.zero_u8,
                    self.zero_i16,
                    self.NOTE_OFFSET,
                    self.N_NOTES,
                    self.N_PITCHES,
                    self.STRIDE,
                    self.FRAME_OFFSET,
                    self.ACTIVE_FRAMES,
                )

    def verify(self, batch: int) -> benchkit.VerifyResult:
        for idx in _pick_audit_indices(batch):
            seq = self.seq_base + idx
            got_chk = self.batch_chks[idx]
            with v16.disabled():
                ref_rvel = array.array("B", [0] * self.roll_len)
                ref_racc = array.array("h", [0] * self.roll_len)
                exp_chk = run_pianoroll_arrow_rmw(
                    self.starts,
                    self.ends,
                    self.pitches,
                    self.vel_batches[idx],
                    self.note_valid,
                    self.frame_valid,
                    ref_rvel,
                    ref_racc,
                    self.zero_u8,
                    self.zero_i16,
                    self.NOTE_OFFSET,
                    self.N_NOTES,
                    self.N_PITCHES,
                    self.STRIDE,
                    self.FRAME_OFFSET,
                    self.ACTIVE_FRAMES,
                )
            if not _strict_val_eq(got_chk, exp_chk):
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"pianoroll_or_arrow chk mismatch at seq={seq}: {got_chk!r} != {exp_chk!r}",
                )
            if idx == batch - 1 and (
                self.roll_vel != ref_rvel or self.roll_acc != ref_racc
            ):
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"pianoroll_or_arrow caller buffer writeback mismatch at seq={seq}",
                )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=self.canonical_digest, aux=aux)


_ACTIVE_INTEROP_POOL: "InteropBoundaryKernel | None" = None


class InteropBoundaryKernel:
    CHUNKS = 4
    CHUNK_LEN = 2_000

    def __init__(self, col: str, seed: int) -> None:
        global _ACTIVE_INTEROP_POOL
        if _ACTIVE_INTEROP_POOL is not None:
            _ACTIVE_INTEROP_POOL.close()
            _ACTIVE_INTEROP_POOL = None

        self.mode, self.execution = col.split("/", 1)
        self.threads = 4 if self.execution == "t4" else 1
        self.free_threaded_build = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
        rng = random.Random(0x56313604 + int(seed))
        self.chunks: list[tuple[list, array.array, memoryview, int]] = []
        for c_idx in range(self.CHUNKS):
            meta_phase = (int(seed) + c_idx * 37) % 200
            events: list = []
            w_list: list[int] = []
            for i in range(self.CHUNK_LEN):
                if (i % 200) == meta_phase:
                    events.append(MetaMessage((i & 7) + 1, i * 12, rng.randrange(1, 500)))
                else:
                    events.append(
                        ChannelFrame(
                            i * 12,
                            (c_idx * 4 + (i & 3)) & 15,
                            24 + rng.randrange(0, 84),
                            32 + rng.randrange(0, 96),
                        )
                    )
                w_list.append(rng.randrange(1, 65_536))
            weights = array.array("q", w_list)
            mv = memoryview(weights)
            bias = ((int(seed) * 131 + c_idx * 997) & 0xFFFF) + 10_000
            self.chunks.append((events, weights, mv, bias))

        self._stop = False
        self._cur_batch = 1
        self._cur_seq_base = 0
        self._errs: list[BaseException] = []
        self._workers: list[threading.Thread] = []
        self._start_barrier: threading.Barrier | None = None
        self._done_barrier: threading.Barrier | None = None
        self.batch_outs: list[list[int]] = []

        if self.threads > 1:
            self._start_barrier = threading.Barrier(self.CHUNKS + 1)
            self._done_barrier = threading.Barrier(self.CHUNKS + 1)
            for c_idx in range(self.CHUNKS):
                t = threading.Thread(
                    target=self._worker_loop, args=(c_idx,), daemon=True
                )
                t.start()
                self._workers.append(t)
            _ACTIVE_INTEROP_POOL = self

        v16.disable()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for seq in (-3, -2, -1):
                self._eval_seq_serial(seq)

        self.seq_base = 0
        self.batch_outs = [[0] * self.CHUNKS]
        self.run_batch(1)
        live0 = tuple(self.batch_outs[0])
        with v16.disabled():
            ref0 = self._eval_seq_serial(0)
        if not _strict_val_eq(live0, ref0):
            raise RuntimeError(f"interop initial canary mismatch: {live0!r} != {ref0!r}")
        self.canonical_digest = _hex_digest(_typed_canonical(live0))
        self.seq_cursor = 1
        self.seq_base = 1

    def close(self) -> None:
        if self._stop or self._start_barrier is None:
            return
        self._stop = True
        try:
            self._start_barrier.wait(timeout=1.0)
        except threading.BrokenBarrierError:
            pass
        for t in self._workers:
            t.join(timeout=1.0)
        self._workers.clear()

    def _worker_loop(self, c_idx: int) -> None:
        assert self._start_barrier is not None and self._done_barrier is not None
        ev, w, mv, base_b = self.chunks[c_idx]
        while True:
            try:
                self._start_barrier.wait()
            except threading.BrokenBarrierError:
                return
            if self._stop:
                return
            try:
                cnt = self._cur_batch
                s_base = self._cur_seq_base
                outs = self.batch_outs
                for b_idx in range(cnt):
                    seq = s_base + b_idx
                    outs[b_idx][c_idx] = _run_interop_chunk(
                        ev, w, mv, base_b + seq * 17
                    )
            except BaseException as exc:  # noqa: BLE001 - propagate worker thread exception
                self._errs.append(exc)
            try:
                self._done_barrier.wait()
            except threading.BrokenBarrierError:
                return

    def _eval_seq_serial(self, seq: int) -> tuple[int, ...]:
        return tuple(
            _run_interop_chunk(ev, w, mv, b + seq * 17)
            for ev, w, mv, b in self.chunks
        )

    def restore(self, batch: int) -> None:
        self.seq_base = self.seq_cursor
        self.seq_cursor += batch
        self.batch_outs = [[0] * self.CHUNKS for _ in range(batch)]

    def run_batch(self, batch: int) -> None:
        if self.threads == 1:
            s_base = self.seq_base
            outs = self.batch_outs
            for b_idx in range(batch):
                seq = s_base + b_idx
                row = outs[b_idx]
                for c_idx in range(self.CHUNKS):
                    ev, w, mv, base_b = self.chunks[c_idx]
                    row[c_idx] = _run_interop_chunk(ev, w, mv, base_b + seq * 17)
            return

        assert self._start_barrier is not None and self._done_barrier is not None
        self._cur_batch = batch
        self._cur_seq_base = self.seq_base
        self._errs.clear()
        self._start_barrier.wait()
        self._done_barrier.wait()
        if self._errs:
            raise self._errs[0]

    def verify(self, batch: int) -> benchkit.VerifyResult:
        for idx in _pick_audit_indices(batch):
            seq = self.seq_base + idx
            got = tuple(self.batch_outs[idx])
            with v16.disabled():
                exp = self._eval_seq_serial(seq)
            if not _strict_val_eq(got, exp):
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"interop mismatch at seq={seq}: {got!r} != {exp!r}",
                )
        gil_now = bool(getattr(sys, "_is_gil_enabled", lambda: True)())
        if (
            self.threads > 1
            and self.free_threaded_build
            and gil_now
            and os.environ.get("PYTHON_GIL") != "1"
        ):
            return benchkit.VerifyResult(
                ok=False,
                digest="",
                error=(
                    "GIL was unexpectedly re-enabled on free-threaded build during @t4 run "
                    "(verify _bench_ref FREE_THREADED and C-extension Py_MOD_GIL_NOT_USED)"
                ),
            )
        aux: dict[str, float] = {}
        if self.threads > 1:
            aux["gil_enabled"] = 1.0 if gil_now else 0.0
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=self.canonical_digest, aux=aux)


def main() -> int:
    py_cols = ["v16/serial", "cpython/serial"]
    tri_cols = ["v16/serial", "cpython/serial", "cpp-o3/serial"]
    reg = benchkit.Registry(flags="-O3 + Highway + DCT8 + unipar")

    # 1. AWFY Polymorphic OOP & PIC (constant N per seed; coprime moduli wrt 99990)
    def _run_deltablue_verified(n: int, init_val: int) -> tuple[int, int, int]:
        # Full n-variable equality chain (all 100 propagation steps folded)
        c_planner = awfy_deltablue_mod._Planner()
        variables = [awfy_deltablue_mod._Variable() for _ in range(n + 1)]
        for i in range(n):
            awfy_deltablue_mod._EqualityConstraint(
                variables[i], variables[i + 1], awfy_deltablue_mod._REQUIRED, c_planner
            )
        awfy_deltablue_mod._StayConstraint(
            variables[n], awfy_deltablue_mod._STRONG_DEFAULT, c_planner
        )
        edit_c = awfy_deltablue_mod._EditConstraint(
            variables[0], awfy_deltablue_mod._PREFERRED, c_planner
        )
        edit_v = awfy_deltablue_mod.vector_with(edit_c)
        plan = c_planner.extract_plan_from_constraints(edit_v)
        chain_acc = 0
        v0 = variables[0]
        vn = variables[n]
        for step in range(100):
            v0.value = init_val + step * 3
            plan.execute()
            chain_acc = (chain_acc * 131 + int(vn.value)) & 0x7FFFFFFFFFFFFFFF
        edit_c.destroy_constraint(c_planner)

        # Full n-variable forward/backward scale+offset projection network
        p_planner = awfy_deltablue_mod._Planner()
        dests = awfy_deltablue_mod.Vector()
        offset_init = 1_000 + init_val * 10
        scale = awfy_deltablue_mod._Variable(10)
        offset = awfy_deltablue_mod._Variable(offset_init)
        src = None
        dst = None
        for i in range(1, n + 1):
            src = awfy_deltablue_mod._Variable(i + (init_val & 31))
            dst = awfy_deltablue_mod._Variable(i)
            dests.append(dst)
            awfy_deltablue_mod._StayConstraint(
                src, awfy_deltablue_mod._DEFAULT, p_planner
            )
            awfy_deltablue_mod._ScaleConstraint(
                src, scale, offset, dst, awfy_deltablue_mod._REQUIRED, p_planner
            )
        assert src is not None and dst is not None
        p_planner.change(src, 17 + (init_val & 15))
        fwd_dst = int(dst.value)
        bwd_target = offset_init + (5 + (init_val & 7)) * 10
        p_planner.change(dst, bwd_target)
        bwd_src = int(round(src.value))

        proj_acc = 0
        p_planner.change(scale, 5)
        for i in range(n):
            proj_acc = (
                proj_acc * 257 + int(round(dests.at(i).value))
            ) & 0x7FFFFFFFFFFFFFFF
        p_planner.change(offset, 2_000 + init_val * 5)
        for i in range(n):
            proj_acc = (
                proj_acc * 257 + int(round(dests.at(i).value))
            ) & 0x7FFFFFFFFFFFFFFF
        return (chain_acc, proj_acc, fwd_dst * 1_000 + bwd_src)

    def make_deltablue(col: str, seed: int):
        n = 50 + int(seed % 13)
        base_p = 200 + int(seed % 53)
        return CallableKernel(
            col,
            lambda seq: _run_deltablue_verified(n, base_p + seq * 7),
            warmup_runs=3,
        )

    def make_poly_sched(col: str, seed: int):
        tasks = [
            IdleTask(),
            WorkerTask(),
            HandlerATask(),
            HandlerBTask(),
            DeviceATask(),
            DeviceBTask(),
        ]
        bias = int((seed % 4093) + 257)
        return CallableKernel(
            col,
            lambda seq: run_poly_scheduler(tasks, 4_000, (bias + seq * 37) & 0xFFFF),
        )

    def make_bounce_towers(col: str, seed: int):
        s_init = (74755 + int(seed % 4093)) & 65535
        disks = 11 + (int(seed % 17) & 1)

        def run_seq(seq: int) -> tuple[int, int, int]:
            rng = awfy_random_mod.Random()
            rng._seed = (s_init + seq * 977) & 65535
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
            to_pile = 1 + (seq & 1)
            other_pile = 3 - to_pile
            tw._move_disks(disks, 0, to_pile)
            base_disk = tw._piles[0]
            if (
                base_disk is None
                or int(base_disk.size) != disks
                or base_disk.next is not None
                or tw._piles[other_pile] is not None
            ):
                raise RuntimeError("Towers source/auxiliary pile invariant violated")
            cur = tw._piles[to_pile]
            pile_hash = 0
            cnt = 0
            w_mul = ((seq + 64) * 13 + 7) & 0xFFFF
            prev_sz = -1
            while cur is not None:
                sz = int(cur.size)
                if sz <= prev_sz:
                    raise RuntimeError("Towers destination stack invariant violated")
                prev_sz = sz
                pile_hash = (pile_hash * 131 + (sz + 1) * w_mul) & 0x7FFFFFFFFFFFFFFF
                cnt += 1
                cur = cur.next
            if cnt != disks:
                raise RuntimeError(f"Towers disk count mismatch: {cnt} != {disks}")
            return (bounces, int(tw._moves_done), pile_hash)

        return CallableKernel(col, run_seq)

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
        base_dt = 0.01 + (seed % 19) * 1e-5

        def run_seq(seq: int) -> float:
            dt_v = base_dt + seq * 1.5625e-7
            sys_nb = awfy_nbody_mod.NBodySystem()
            for _ in range(1_500):
                sys_nb.advance(dt_v)
            return sys_nb.energy()

        return CallableKernel(col, run_seq)

    def make_spectral(col: str, seed: int):
        n = 48 + int(seed % 13)
        base_u0 = 1.0 + (seed % 17) * 0.0625
        return CallableKernel(
            col,
            lambda seq: run_spectral_norm(n, base_u0 + seq * 0.00390625),
        )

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
            prepare=lambda col, seed: JacobiKernel(col, seed),
        )
    )

    # 3. CLBG & AWFY Recursion / Allocation / CFG
    def make_storage_trees(col: str, seed: int):
        base_s = 257 + int(seed % 4093)
        return CallableKernel(
            col,
            lambda seq: run_storage_and_trees(base_s + seq * 31),
        )

    def make_fannkuch(col: str, seed: int):
        base_tok = 200 + int(seed % 997)

        def run_seq(seq: int) -> tuple[int, int, int]:
            tok = base_tok + seq * 13
            return run_fannkuch_redux(7, tok % 7, tok)

        return CallableKernel(col, run_seq)

    def make_sieve_queens(col: str, seed: int):
        sz = 4_500 + int(seed % 251)
        half = sz // 2
        tail_span = sz - half
        base_cut = int(seed % 97)

        def run_seq(seq: int) -> tuple[int, int, int]:
            flags = [True] * sz
            cut_idx = half + ((base_cut + (seq + 32) * 37) % tail_span)
            flags[cut_idx] = False
            primes = awfy_sieve_mod.Sieve._sieve(flags, sz)

            q = awfy_queens_mod.Queens()
            q_ok = 1 if q.benchmark() else 0
            rows = q._queen_rows
            if rows is None or len(rows) != 8:
                raise RuntimeError("Queens failed to populate _queen_rows")

            q2 = awfy_queens_mod.Queens()
            q2._free_rows = [True] * 8
            q2._free_maxs = [True] * 16
            q2._free_mins = [True] * 16
            q2._queen_rows = [-1] * 8
            r0 = (base_cut + seq) & 7
            q2._queen_rows[r0] = 0
            q2.set_row_column(r0, 0, False)
            if not q2.place_queen(1):
                raise RuntimeError(f"Queens seeded row {r0} failed")

            w_base = (seq + 64) * 17 + 3
            h = 0
            for idx, col_pos in enumerate(q2._queen_rows):
                h = (h * 131 + (col_pos + 2) * (w_base + idx)) & 0x7FFFFFFFFFFFFFFF
            for step in range(32):
                f_idx = (cut_idx + step * 97) % sz
                h = ((h << 1) ^ (1 if flags[f_idx] else 0)) & 0x7FFFFFFFFFFFFFFF
            return (primes, q_ok, h)

        return CallableKernel(col, run_seq)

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
    def _fold_awfy_json_value(val) -> int:
        if val.is_null():
            return 0x13579BDF
        if val.is_boolean():
            return 0x2468ACE1 if val.is_true() else 0x11223344
        if val.is_number():
            s = val.as_string()
            h = 0x517CC1B7
            for ch in s:
                h = ((h * 131) ^ ord(ch)) & 0x7FFFFFFFFFFFFFFF
            return h
        if val.is_string():
            s = val._string
            h = 0x9E3779B9
            for ch in s:
                h = ((h * 257) + ord(ch)) & 0x7FFFFFFFFFFFFFFF
            return h
        if val.is_array():
            arr = val.as_array()
            h = 0xA5A50000 ^ arr.size()
            for idx in range(arr.size()):
                h = (
                    (h * 65599) ^ _fold_awfy_json_value(arr.get(idx))
                ) & 0x7FFFFFFFFFFFFFFF
            return h
        obj = val.as_object()
        h = 0x5A5A0000 ^ obj.size()
        for idx in range(obj.size()):
            k = obj._names.at(idx)
            v = obj._values.at(idx)
            kh = 0
            for ch in k:
                kh = ((kh * 137) + ord(ch)) & 0x7FFFFFFFFFFFFFFF
            h = (
                (h * 1315423911) ^ kh ^ _fold_awfy_json_value(v)
            ) & 0x7FFFFFFFFFFFFFFF
        return h

    def make_awfy_json(col: str, seed: int):
        base_rid = 1_100_500 + int(seed % 997)
        base_f = -112.75 - (seed % 17) * 0.125

        def build_doc(seq: int) -> str:
            rid = base_rid + seq * 17
            delta_f = base_f - ((seq + 32) % 64) * 0.125
            tag_code = 10_000 + ((seq + 32) * 37) % 89_999
            return (
                '{"head":{"requestCounter":'
                + str(rid)
                + ',"locale":"zh-CN/奏鸣曲 — Café µs","gain":'
                + f"{delta_f:.3f}"
                + '},"operations":[["destroy","w54"],["set","w2",{"activeControl":"w99"}],'
                + '["create","w95","rwt.widgets.Composite",{"parent":"w53","style":["NONE"],'
                + '"bounds":[0,0,1008,586],"children":["w96","w97"],"tabIndex":-1}],'
                + '["create","w98","rwt.widgets.Text",{"text":"TableViewer\\nLine2\\tΔt_'
                + f"{tag_code:05d}"
                + '\\"\\/\\\\","activeKeys":["#13","#27"],"enabled":true,"muted":false,"nullField":null}]]}'
            )

        def run_seq(seq: int) -> int:
            src = build_doc(seq)
            val = awfy_json_mod._Parser(src).parse()
            rc = int(
                val.as_object().get("head").as_object().get("requestCounter").as_string()
            )
            return (_fold_awfy_json_value(val) ^ (rc * 1009)) & 0x7FFFFFFFFFFFFFFF

        return CallableKernel(col, run_seq)

    # 4. PEP 3118 SIMD Buffer Bandwidth (dot f64 + narrow-int piano-roll/Arrow RMW)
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
    reg.add_case(
        benchkit.CaseDef(
            id="simd_buffers/pianoroll_or_arrow@serial",
            operation="simd_buffers",
            axes={"workload": "pianoroll_or_arrow"},
            work_units=PianorollArrowKernel.WORK_BYTES,
            unit="bytes",
            columns=tri_cols,
            prepare=lambda col, seed: PianorollArrowKernel(col, seed),
        )
    )

    # 5. Data Runtime (AWFY JSON Parser, Keyed Sort, SMF MIDI Roundtrip, Dense Dict Grouping)
    def make_dict_event_group(col: str, seed: int):
        events = _build_dict_event_stream(seed)
        base_bias = 500 + int(seed % 997)
        return CallableKernel(
            col,
            lambda seq: run_dict_event_group(events, base_bias + seq * 17),
        )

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
    reg.add_case(
        benchkit.CaseDef(
            id="data_runtime/midi_smf_roundtrip@serial",
            operation="data_runtime",
            axes={"workload": "midi_smf_roundtrip"},
            work_units=1,
            unit="calls",
            columns=tri_cols,
            prepare=lambda col, seed: MidiSmfRoundtripKernel(col, seed),
        )
    )
    reg.add_case(
        benchkit.CaseDef(
            id="data_runtime/dict_event_group@serial",
            operation="data_runtime",
            axes={"workload": "dict_event_group"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=make_dict_event_group,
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

    # 7. C-Extension Boundary & Free-Threading Interop (`@serial` in CI; `@t4` for local 3.15t)
    reg.add_case(
        benchkit.CaseDef(
            id="interop/c_boundary_mix@serial",
            operation="interop",
            axes={"workload": "c_boundary_mix"},
            work_units=1,
            unit="calls",
            columns=py_cols,
            prepare=lambda col, seed: InteropBoundaryKernel(col, seed),
        )
    )
    reg.add_case(
        benchkit.CaseDef(
            id="interop/c_boundary_mix@t4",
            operation="interop",
            axes={"workload": "c_boundary_mix"},
            work_units=1,
            unit="calls",
            columns=["v16/t4", "cpython/t4"],
            prepare=lambda col, seed: InteropBoundaryKernel(col, seed),
        )
    )

    try:
        return reg.run_cli()
    finally:
        if _ACTIVE_INTEROP_POOL is not None:
            _ACTIVE_INTEROP_POOL.close()


if __name__ == "__main__":
    raise SystemExit(main())
