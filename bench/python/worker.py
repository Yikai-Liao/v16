# SPDX-License-Identifier: MIT
"""Authoritative 7-Operation / 17-Case CI Benchmark Worker for V16 Python 3.15+ JIT.

Managed portably via `uv` (`pyproject.toml` + `uv.lock`) and `nanobind` (`v16._bench_ref`).
Covers orthogonal compiler/runtime failure modes within a fast (<20s local / <35s CI) budget:
  1. awfy_oop     : DeltaBlue (megamorphic/polymorphic constraints), 6-Way PolyScheduler (4-way PIC + megamorphic), Bounce+Towers (field unboxing & linked stacks) [calls / latency]
  2. numeric_loops: CLBG N-Body, CLBG Spectral-Norm, PolyBench Jacobi-2D stencil [calls / latency]
  3. control_alloc: CLBG BinaryTrees + AWFY Storage, CLBG Fannkuch-Redux, AWFY Sieve + Queens [calls / latency]
  4. simd_buffers : PEP 3118 Highway Dot (1.28 MB/call f64), Narrow-Int Piano-Roll + Arrow Validity Bitmap RMW (130,560 B/call int16/uint8) [bytes / throughput]
  5. data_runtime : AWFY Pure-Python JSON Parser, Slotted Keyed Sort, SMF Format-1 MIDI Roundtrip (symusic-style), Dense Dict Event Grouping [calls / latency]
  6. jit_lifecycle: Cold Compile + Warmup Tax Gate (fresh FunctionType codegen per batch) [calls / latency]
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


def _make_jacobi_templates(
    n: int, bias: float
) -> tuple[list[list[float]], list[list[float]]]:
    a = [[(i * (j + 2.0) + bias) / n for j in range(n)] for i in range(n)]
    b = [[(i * (j + 3.0) + bias) / n for j in range(n)] for i in range(n)]
    return (a, b)


def run_jacobi_2d_grid(
    a: list[list[float]], b: list[list[float]], steps: int
) -> float:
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
    checksum = 0.0
    for i in range(1, n - 1):
        row = a[i]
        wi = i * 0.03125 + 0.5
        for j in range(1, n - 1):
            checksum += row[j] * (wi + (j & 7) * 0.0625)
    return checksum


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


def run_fannkuch_redux(n: int, rot: int, tap_limit: int = 64) -> int:
    perm1 = [(i + rot) % n for i in range(n)]
    if (tap_limit & 1) == 1:
        perm1[0], perm1[1] = perm1[1], perm1[0]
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
        if visited < tap_limit:
            prefix_trace = ((prefix_trace * 131) + flips * 17 + perm1[rot % n]) & 0xFFFFFF
        visited += 1
        while True:
            if r == n:
                return (checksum << 32) ^ (prefix_trace << 8) ^ max_flips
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
            # CC64 sustain pedal on/off + occasional CC11 expression
            if (step & 1) == 0:
                raw_events.append((cur_tick, 1, 0xB0 | ch, 64, 127))
                raw_events.append((cur_tick + dur - 15, 1, 0xB0 | ch, 64, 0))
            if (step % 5) == 0:
                raw_events.append((cur_tick + 30, 1, 0xB0 | ch, 11, 70 + rng.randrange(55)))
            # Pitch bend sweep
            if (step & 1) == 1:
                pb = 8192 + rng.randrange(-2048, 2049)
                raw_events.append((cur_tick + 20, 2, 0xE0 | ch, pb & 0x7F, (pb >> 7) & 0x7F))
            # 4-note dense chord (mix explicit 0x80 Note Off and velocity-0 0x90 Running Status)
            for iv in chord:
                p = min(120, root + iv)
                vel = 48 + rng.randrange(76)
                raw_events.append((cur_tick, 3, 0x90 | ch, p, vel))
                if (step & 1) == 0:
                    # Velocity-0 Note On triggers Running Status compression on release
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
) -> tuple[int, int, int]:
    """Group and aggregate events across heterogeneous local dicts and module dicts."""
    active: dict[tuple[int, int], int] = {}
    grouped: dict[tuple[str, int], int] = {}
    section_totals: dict[str, int] = {name: 0 for name in _INSTR_SECTIONS}
    window: dict[tuple[int, int], int] = {}
    _MODULE_BAR_SUMMARY.clear()

    evicted_acc = 0
    last_bar = 0
    for tick, ch, kind, key_id, val in events:
        ch_w = _MODULE_CHANNEL_WEIGHTS[ch]
        sec = _INSTR_SECTIONS[ch & 3]
        bar = tick >> 9
        if kind == 1:
            nkey = (ch, key_id)
            active[nkey] = (tick << 8) | val
            wkey = (ch, bar)
            prev = window.get(wkey)
            gain = val * ch_w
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
            grouped[gkey] = grouped.get(gkey, 0) + (val + bias) * ch_w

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
# Kernel Wrappers Speaking benchkit.ipc.v1
# ----------------------------------------------------------------------------
class CallableKernel:
    def __init__(self, col: str, fn, alt_fn=None, warmup_runs: int = 3) -> None:
        self.mode = col.split("/", 1)[0]
        self.fn = fn
        self.alt_fn = alt_fn
        v16.disable()
        self.expected = self.fn()
        self.expected_alt = self.alt_fn() if self.alt_fn is not None else self.expected
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for _ in range(warmup_runs):
                self.fn()
                if self.alt_fn is not None:
                    self.alt_fn()
        self.last = None
        self.last_alt = None

    def restore(self, batch: int) -> None:
        pass

    def run_batch(self, batch: int) -> None:
        f0 = self.fn
        f1 = self.alt_fn
        if f1 is None:
            val = None
            for _ in range(batch):
                val = f0()
            self.last = val
            self.last_alt = val
            return
        v0 = None
        v1 = None
        for idx in range(batch):
            if (idx & 1) == 0:
                v0 = f0()
            else:
                v1 = f1()
        self.last = v0
        self.last_alt = v1

    def verify(self, batch: int) -> benchkit.VerifyResult:
        if self.last != self.expected:
            return benchkit.VerifyResult(
                ok=False, digest="", error=f"Oracle mismatch: {self.last!r} != {self.expected!r}"
            )
        if batch >= 2 and self.alt_fn is not None and self.last_alt != self.expected_alt:
            return benchkit.VerifyResult(
                ok=False,
                digest="",
                error=f"Alt-input oracle mismatch: {self.last_alt!r} != {self.expected_alt!r}",
            )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=_hex_digest(repr(self.expected)), aux=aux)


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
        self.cpp_batch = _bench_ref.OrderBatch(pairs, 1) if self.mode == "cpp-o3" else None
        self.work_lists: list[list] = []

        v16.disable()
        ref = list(self.master)
        ref.sort(key=lambda o: o.score * 0.8 + o.bonus)
        self.expected = [
            ref[0].tag,
            ref[self.N // 2].tag,
            ref[-1].tag,
            _fold_order_tags(ref),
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
            exp_fold = _fold_order_tags(lst)
            for earlier in self.work_lists[:-1]:
                if _fold_order_tags(earlier) != exp_fold:
                    return benchkit.VerifyResult(
                        ok=False, digest="", error="sort intermediate batch list mismatch"
                    )
            got = [
                lst[0].tag,
                lst[self.N // 2].tag,
                lst[-1].tag,
                exp_fold,
            ]
        if got != self.expected:
            return benchkit.VerifyResult(
                ok=False, digest="", error=f"sort mismatch: {got} != {self.expected}"
            )
        return benchkit.VerifyResult(ok=True, digest=_hex_digest(repr(got)))


class ColdCompileKernel:
    """Forces distinct bytecode + co_consts analysis, SSA, RegAlloc & codegen per call."""

    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        self.bias = int((seed % 997) + 3)
        self.seed_mod = int(seed % 29)
        self.n = 4_000
        v16.disable()
        self.expected0 = _cold_ref_eval(self.n, self.bias, 257 + self.seed_mod)
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=1)
        self.fresh_fns: list = []
        self.results: list[int] = []
        self.compiled_before = 0

    def restore(self, batch: int) -> None:
        if self.mode == "v16":
            self.compiled_before = int(v16.stats().get("compiled_functions", 0))
        code = _cold_template.__code__
        base_consts = code.co_consts
        fns = []
        for idx in range(batch):
            addend = 257 + ((idx + self.seed_mod) % 29)
            patched_consts = tuple(
                (addend if (type(c) is int and c == 257) else c) for c in base_consts
            )
            fn = types.FunctionType(
                code.replace(co_name=f"_cold_{idx}", co_consts=patched_consts),
                globals(),
                f"_cold_{idx}",
                None,
                None,
            )
            fn.__annotations__ = {"n": int, "bias": int, "return": int}
            fns.append(fn)
        self.fresh_fns = fns
        self.results = [0] * batch

    def run_batch(self, batch: int) -> None:
        n, b = self.n, self.bias
        out = self.results
        for idx, fn in enumerate(self.fresh_fns):
            fn(16, b)
            fn(16, b)
            out[idx] = int(fn(n, b))

    def verify(self, batch: int) -> benchkit.VerifyResult:
        for idx in range(batch):
            addend = 257 + ((idx + self.seed_mod) % 29)
            exp = _cold_ref_eval(self.n, self.bias, addend)
            if self.results[idx] != exp:
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=f"cold compile mismatch at idx={idx}: {self.results[idx]} != {exp}",
                )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            compiled_now = int(st.get("compiled_functions", 0))
            if compiled_now - self.compiled_before < batch:
                return benchkit.VerifyResult(
                    ok=False,
                    digest="",
                    error=(
                        f"cold gate compiled only {compiled_now - self.compiled_before} "
                        f"of {batch} distinct functions"
                    ),
                )
            aux["compiled_fns"] = float(compiled_now)
        return benchkit.VerifyResult(ok=True, digest=_hex_digest(str(self.expected0)), aux=aux)


class MidiSmfRoundtripKernel:
    def __init__(self, col: str, seed: int) -> None:
        self.mode = col.split("/", 1)[0]
        self.smf_bytes = _build_synthetic_smf(seed)
        v16.disable()
        exp_bytes, exp_notes, exp_hash, exp_sec = run_midi_smf_roundtrip(self.smf_bytes)
        self.expected_bytes = exp_bytes
        self.expected_checksum = f"{exp_notes}:{exp_hash:016x}:{exp_sec:.4f}"
        self.expected_digest = hashlib.sha256(
            exp_bytes + b"|" + self.expected_checksum.encode("ascii")
        ).hexdigest()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for _ in range(3):
                run_midi_smf_roundtrip(self.smf_bytes)
        self.last_bytes = b""
        self.last_checksum = ""

    def restore(self, batch: int) -> None:
        pass

    def run_batch(self, batch: int) -> None:
        raw = self.smf_bytes
        out_b = b""
        notes = 0
        nhash = 0
        dsec = 0.0
        if self.mode == "cpp-o3":
            fn = _bench_ref.midi_smf_roundtrip
            for _ in range(batch):
                out_b, notes, nhash, dsec = fn(raw)
        else:
            for _ in range(batch):
                out_b, notes, nhash, dsec = run_midi_smf_roundtrip(raw)
        self.last_bytes = out_b
        self.last_checksum = f"{notes}:{nhash:016x}:{dsec:.4f}"

    def verify(self, batch: int) -> benchkit.VerifyResult:
        if self.last_bytes != self.expected_bytes or self.last_checksum != self.expected_checksum:
            return benchkit.VerifyResult(
                ok=False,
                digest="",
                error=(
                    f"SMF roundtrip mismatch: len={len(self.last_bytes)} vs "
                    f"{len(self.expected_bytes)}, chk={self.last_checksum!r} vs "
                    f"{self.expected_checksum!r}"
                ),
            )
        digest = hashlib.sha256(
            self.last_bytes + b"|" + self.last_checksum.encode("ascii")
        ).hexdigest()
        if digest != self.expected_digest:
            return benchkit.VerifyResult(ok=False, digest="", error="SMF SHA-256 digest mismatch")
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=digest, aux=aux)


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
        self.velocities = array.array("B", vels)
        self.note_valid = array.array("B", note_valid)
        self.frame_valid = array.array("B", frame_valid)

        roll_len = self.N_PITCHES * self.STRIDE
        self.roll_vel = array.array("B", [0] * roll_len)
        self.roll_acc = array.array("h", [0] * roll_len)
        self.zero_u8 = bytes(roll_len)
        self.zero_i16 = array.array("h", [0] * roll_len)

        v16.disable()
        self.expected_chk = run_pianoroll_arrow_rmw(
            self.starts,
            self.ends,
            self.pitches,
            self.velocities,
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
        self.expected_digest = hashlib.sha256(
            memoryview(self.roll_acc).tobytes()
            + memoryview(self.roll_vel).tobytes()
            + f":{self.expected_chk}".encode("ascii")
        ).hexdigest()
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for _ in range(3):
                run_pianoroll_arrow_rmw(
                    self.starts,
                    self.ends,
                    self.pitches,
                    self.velocities,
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
        self.last_chk = 0

    def restore(self, batch: int) -> None:
        pass

    def run_batch(self, batch: int) -> None:
        res = 0
        if self.mode == "cpp-o3":
            fn = _bench_ref.pianoroll_arrow_rmw
            for _ in range(batch):
                res = fn(
                    self.starts,
                    self.ends,
                    self.pitches,
                    self.velocities,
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
            for _ in range(batch):
                res = run_pianoroll_arrow_rmw(
                    self.starts,
                    self.ends,
                    self.pitches,
                    self.velocities,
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
        self.last_chk = int(res)

    def verify(self, batch: int) -> benchkit.VerifyResult:
        digest = hashlib.sha256(
            memoryview(self.roll_acc).tobytes()
            + memoryview(self.roll_vel).tobytes()
            + f":{self.last_chk}".encode("ascii")
        ).hexdigest()
        if self.last_chk != self.expected_chk or digest != self.expected_digest:
            return benchkit.VerifyResult(
                ok=False,
                digest="",
                error=(
                    f"pianoroll_or_arrow mismatch: chk={self.last_chk} vs {self.expected_chk}, "
                    f"digest={digest[:16]} vs {self.expected_digest[:16]}"
                ),
            )
        aux: dict[str, float] = {}
        if self.mode == "v16":
            st = v16.stats()
            aux["compiled_fns"] = float(st.get("compiled_functions", 0))
            aux["bailouts"] = float(st.get("bailouts", 0))
        return benchkit.VerifyResult(ok=True, digest=digest, aux=aux)


class InteropBoundaryKernel:
    CHUNKS = 4
    CHUNK_LEN = 2_000

    def __init__(self, col: str, seed: int) -> None:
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
            bias = ((int(seed) * 131 + c_idx * 997) & 0xFFFF) + 17
            self.chunks.append((events, weights, mv, bias))

        v16.disable()
        self.expected = tuple(_run_interop_chunk(ev, w, mv, b) for ev, w, mv, b in self.chunks)
        _reset_v16_stats()
        if self.mode == "v16":
            v16.enable(warmup=2)
            for _ in range(3):
                for ev, w, mv, b in self.chunks:
                    _run_interop_chunk(ev, w, mv, b)
        self.last: tuple[int, ...] = ()

    def restore(self, batch: int) -> None:
        pass

    def run_batch(self, batch: int) -> None:
        if self.threads == 1:
            out = [0, 0, 0, 0]
            for _ in range(batch):
                for c_idx in range(self.CHUNKS):
                    ev, w, mv, b = self.chunks[c_idx]
                    out[c_idx] = _run_interop_chunk(ev, w, mv, b)
            self.last = tuple(out)
            return

        out = [0, 0, 0, 0]
        errs: list[BaseException] = []

        def _worker(c_idx: int) -> None:
            try:
                ev, w, mv, b = self.chunks[c_idx]
                val = 0
                for _ in range(batch):
                    val = _run_interop_chunk(ev, w, mv, b)
                out[c_idx] = val
            except BaseException as exc:  # noqa: BLE001 - propagate worker thread exception
                errs.append(exc)

        workers = [threading.Thread(target=_worker, args=(i,)) for i in range(self.CHUNKS)]
        for t in workers:
            t.start()
        for t in workers:
            t.join()
        if errs:
            raise errs[0]
        self.last = tuple(out)

    def verify(self, batch: int) -> benchkit.VerifyResult:
        if self.last != self.expected:
            return benchkit.VerifyResult(
                ok=False,
                digest="",
                error=f"interop mismatch: {self.last!r} != {self.expected!r}",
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
        return benchkit.VerifyResult(ok=True, digest=_hex_digest(repr(self.last)), aux=aux)


def main() -> int:
    py_cols = ["v16/serial", "cpython/serial"]
    tri_cols = ["v16/serial", "cpython/serial", "cpp-o3/serial"]
    reg = benchkit.Registry(flags="-O3 + Highway + DCT8 + unipar")

    # 1. AWFY Polymorphic OOP & PIC
    def _run_deltablue_verified(n: int, probe_in: int) -> tuple[int, int]:
        awfy_deltablue_mod._Planner.chain_test(n)
        awfy_deltablue_mod._Planner.projection_test(n)
        planner = awfy_deltablue_mod._Planner()
        scale = awfy_deltablue_mod._Variable(7)
        offset = awfy_deltablue_mod._Variable(300)
        src = awfy_deltablue_mod._Variable(probe_in)
        mid = awfy_deltablue_mod._Variable(0)
        dst = awfy_deltablue_mod._Variable(0)
        awfy_deltablue_mod._StayConstraint(src, awfy_deltablue_mod._DEFAULT, planner)
        awfy_deltablue_mod._EqualityConstraint(src, mid, awfy_deltablue_mod._REQUIRED, planner)
        awfy_deltablue_mod._ScaleConstraint(
            mid, scale, offset, dst, awfy_deltablue_mod._REQUIRED, planner
        )
        planner.change(src, probe_in + n)
        v_fwd = dst.value
        planner.change(scale, 11)
        return (int(v_fwd), int(dst.value))

    def make_deltablue(col: str, seed: int):
        n0 = 50 + int(seed % 15)
        n1 = n0 + 2
        p0 = 13 + int(seed % 53)
        return CallableKernel(
            col,
            lambda: _run_deltablue_verified(n0, p0),
            alt_fn=lambda: _run_deltablue_verified(n1, p0 + 19),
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
        bias = int((seed % 4093) + 7)
        return CallableKernel(
            col,
            lambda: run_poly_scheduler(tasks, 4_000, bias),
            alt_fn=lambda: run_poly_scheduler(tasks, 4_000, bias + 257),
        )

    def make_bounce_towers(col: str, seed: int):
        s_init = (74755 + int(seed % 4093)) & 65535
        disks = 11 + int(seed & 1)

        def run_with(seed_v: int, d_cnt: int) -> int:
            rng = awfy_random_mod.Random()
            rng._seed = seed_v
            balls = [awfy_bounce_mod.Ball(rng) for _ in range(100)]
            bounces = 0
            for _ in range(40):
                for ball in balls:
                    if ball.bounce():
                        bounces += 1
            tw = awfy_towers_mod.Towers()
            tw._piles = [None, None, None]
            tw._build_tower_at(0, d_cnt)
            tw._moves_done = 0
            tw._move_disks(d_cnt, 0, 1)
            return bounces * 100_000 + tw._moves_done

        return CallableKernel(
            col,
            lambda: run_with(s_init, disks),
            alt_fn=lambda: run_with((s_init + 977) & 65535, disks),
        )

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
        dt0 = 0.01 + (seed % 19) * 1e-5
        dt1 = dt0 + 2e-5

        def run_dt(dt_v: float) -> str:
            sys_nb = awfy_nbody_mod.NBodySystem()
            for _ in range(1_500):
                sys_nb.advance(dt_v)
            return f"{sys_nb.energy():.7f}"

        return CallableKernel(col, lambda: run_dt(dt0), alt_fn=lambda: run_dt(dt1))

    def make_spectral(col: str, seed: int):
        n = 48 + int(seed % 7)
        u0 = 1.0 + (seed % 13) * 0.05
        return CallableKernel(
            col,
            lambda: f"{run_spectral_norm(n, u0):.7f}",
            alt_fn=lambda: f"{run_spectral_norm(n, u0 + 0.125):.7f}",
        )

    def make_jacobi(col: str, seed: int):
        bias = (seed % 23) * 0.125
        tpl_a0, tpl_b0 = _make_jacobi_templates(40, bias)
        tpl_a1, tpl_b1 = _make_jacobi_templates(38, bias + 0.375)

        def run_grid(ta: list[list[float]], tb: list[list[float]]) -> str:
            ga = [row[:] for row in ta]
            gb = [row[:] for row in tb]
            return f"{run_jacobi_2d_grid(ga, gb, 6):.6f}"

        return CallableKernel(
            col,
            lambda: run_grid(tpl_a0, tpl_b0),
            alt_fn=lambda: run_grid(tpl_a1, tpl_b1),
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
            prepare=make_jacobi,
        )
    )

    # 3. CLBG & AWFY Recursion / Allocation / CFG
    def make_storage_trees(col: str, seed: int):
        s = int(seed)
        return CallableKernel(
            col,
            lambda: run_storage_and_trees(s),
            alt_fn=lambda: run_storage_and_trees(s + 31),
        )

    def make_fannkuch(col: str, seed: int):
        rot0 = int(seed % 7)
        tap0 = 32 + int(seed % 97)
        rot1 = (rot0 + 3) % 7
        return CallableKernel(
            col,
            lambda: run_fannkuch_redux(7, rot0, tap0),
            alt_fn=lambda: run_fannkuch_redux(7, rot1, tap0 + 1),
        )

    def make_sieve_queens(col: str, seed: int):
        sz0 = 4_500 + int(seed % 251)
        sz1 = sz0 + 37

        def run_sz(sz_v: int) -> int:
            primes = awfy_sieve_mod.Sieve._sieve([True] * sz_v, sz_v)
            q_ok = 1 if awfy_queens_mod.Queens().benchmark() else 0
            return primes * 10 + q_ok

        return CallableKernel(col, lambda: run_sz(sz0), alt_fn=lambda: run_sz(sz1))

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
                h = ((h * 65599) ^ _fold_awfy_json_value(arr.get(idx))) & 0x7FFFFFFFFFFFFFFF
            return h
        obj = val.as_object()
        h = 0x5A5A0000 ^ obj.size()
        for idx in range(obj.size()):
            k = obj._names.at(idx)
            v = obj._values.at(idx)
            kh = 0
            for ch in k:
                kh = ((kh * 137) + ord(ch)) & 0x7FFFFFFFFFFFFFFF
            h = ((h * 1315423911) ^ kh ^ _fold_awfy_json_value(v)) & 0x7FFFFFFFFFFFFFFF
        return h

    def make_awfy_json(col: str, seed: int):
        req_id = 4 + int(seed % 997)
        bias_f = -12.75 + (seed % 11) * 0.125

        def build_doc(rid: int, delta_f: float, tag_str: str) -> str:
            return (
                '{"head":{"requestCounter":'
                + str(rid)
                + ',"locale":"zh-CN/奏鸣曲 — Café µs","gain":'
                + f"{delta_f:.3f}"
                + '},"operations":[["destroy","w54"],["set","w2",{"activeControl":"w99"}],'
                + '["create","w95","rwt.widgets.Composite",{"parent":"w53","style":["NONE"],'
                + '"bounds":[0,0,1008,586],"children":["w96","w97"],"tabIndex":-1}],'
                + '["create","w98","rwt.widgets.Text",{"text":"TableViewer\\nLine2\\t'
                + tag_str
                + '\\"\\/\\\\","activeKeys":["#13","#27"],"enabled":true,"muted":false,"nullField":null}]]}'
            )

        doc0 = build_doc(req_id, bias_f, "Δt_α")
        doc1 = build_doc(req_id + 17, bias_f + 1.5, "Δt_β")

        def parse_and_fold(src: str) -> int:
            val = awfy_json_mod._Parser(src).parse()
            rc = int(val.as_object().get("head").as_object().get("requestCounter").as_string())
            return (_fold_awfy_json_value(val) ^ (rc * 1009)) & 0x7FFFFFFFFFFFFFFF

        return CallableKernel(
            col,
            lambda: parse_and_fold(doc0),
            alt_fn=lambda: parse_and_fold(doc1),
        )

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
        events0 = _build_dict_event_stream(seed)
        events1 = _build_dict_event_stream(seed + 101)
        return CallableKernel(
            col,
            lambda: run_dict_event_group(events0),
            alt_fn=lambda: run_dict_event_group(events1),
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

    return reg.run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
