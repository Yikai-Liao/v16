# SPDX-License-Identifier: MIT
import math
import random
import struct
import hashlib
class SlottedOrder:
    __slots__ = ("score", "bonus", "tag")

    def __init__(self, score, bonus, tag) :
        self.score = score
        self.bonus = bonus
        self.tag = tag


class PriorityOrder(SlottedOrder):
    __slots__ = ("tier",)

    def __init__(self, score, bonus, tag, tier) :
        super().__init__(score, bonus, tag)
        self.tier = tier


class PlainOrder:
    def __init__(self, score, bonus, tag, label) :
        self.score = score
        self.bonus = bonus
        self.tag = tag
        if (tag & 1) == 0:
            self.label = label


def _clone_order_item(obj, new_bonus):
    t = type(obj)
    if t is SlottedOrder:
        return SlottedOrder(obj.score, new_bonus, obj.tag)
    if t is PriorityOrder:
        return PriorityOrder(obj.score, new_bonus, obj.tag, obj.tier)
    lbl = getattr(obj, "label", "ord")
    return PlainOrder(obj.score, new_bonus, obj.tag, lbl)


def _fold_order_tags(items) :
    h = 0x9E3779B97F4A7C15
    for idx, obj in enumerate(items):
        term = (int(obj.tag) + idx + 1) & 0xFFFFFFFFFFFFFFFF
        h = ((h * 1315423911) ^ term) & 0x7FFFFFFFFFFFFFFF
    return h


class MidiNote:
    def __init__(self, velocity, pitch, start, end) :
        self.velocity = velocity
        self.pitch = pitch
        self.start = start
        self.end = end


class MidiControl:
    def __init__(self, time, number, value) :
        self.time = time
        self.number = number
        self.value = value


class MidiTempo:
    def __init__(self, time, tempo) :
        self.time = time
        self.tempo = tempo


class MidiPitchBend:
    def __init__(self, time, value) :
        self.time = time
        self.value = value


def _append_vlq(buf, delta) :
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


def _build_synthetic_smf(seed, n_tracks=3, steps=255) :
    """Deterministically generate a multi-track SMF Format-1 stream."""
    rng = random.Random(0x56313601 + int(seed))
    tpq = 480
    n_inst_tracks = n_tracks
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
    for ch_idx in range(n_inst_tracks):
        ch = ch_idx & 15
        raw_events = []
        base_pitch = 48 + (ch_idx % 4) * 12
        cur_tick = 0
        for step in range(steps):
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


def _patch_smf_mpq(base_smf, seq) :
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


def run_midi_smf_roundtrip(data) :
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

    tempos = []
    tracks = []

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
        active = {}
        notes = []
        controls = []
        bends = []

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
        events = []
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



class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y


def crown(seed):
    output = []
    escaped = None
    total = 0
    for i in range(256):
        point = Point(seed + i, i * 2)
        alias = point
        try:
            value = (point.x + point.y) // (0 if i == 131 else 3)
        except ZeroDivisionError:
            escaped = (point, alias)
            value = (1 << 65) + point.x
        total += value
        output.append(value)
    assert escaped[0] is escaped[1]
    return total, tuple(output)


def json_parser(seed, mode='base'):
    import pathlib
    import sys
    awfy_dir = str(pathlib.Path(__file__).resolve().parent / 'awfy')
    if awfy_dir not in sys.path:
        sys.path.insert(0, awfy_dir)
    import json_bench
    import json
    sample = 'a\\\"\n\r\t\b\f/éΩ' if mode == 'escaped' else 'éΩ😀\\\n'
    data = {'seed': seed, 'items': [{'x': seed + i, 's': sample * (3 if mode == 'escaped' else 1) + str((seed + i) % 19)} for i in range(32)]}
    if mode == 'deep':
        for level in range(17):
            data = {'depth': level, 'child': data}
    text = json.dumps(data, ensure_ascii=False)
    parsed = json_bench._Parser(text).parse()
    return _fold_awfy_json_value(parsed)


def _fold_awfy_json_value(val):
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


def fold_json(value):
    if isinstance(value, dict):
        return tuple((key, fold_json(item)) for key, item in value.items())
    if isinstance(value, list):
        return tuple(fold_json(item) for item in value)
    return value


def keyed_sort(seed, mode='base'):
    items = [PlainOrder(((seed + i * 17) % 4093) * 0.125, ((seed + i * 7) % 53) * 0.25,
                        i, str(i)) for i in range(15000)]
    if mode == 'ties':
        for obj in items:
            obj.score = float(((obj.tag * 13) + (seed % 97)) % 7)
            obj.bonus = -0.0 if ((obj.tag + (seed % 89)) & 1) else 0.0
    elif mode == 'skewed':
        for obj in items:
            obj.score = float(seed % 53) if (obj.tag % 5 != 0) else float((seed + obj.tag * 31) % 4093)
    items.sort(key=lambda item: item.score * 1.0000001 + item.bonus)
    return _fold_order_tags(items)


def heap_push(heap, item):
    heap.append(item)
    i = len(heap) - 1
    while i:
        parent = (i - 1) // 2
        if heap[parent] <= item:
            break
        heap[i] = heap[parent]
        i = parent
    heap[i] = item


def heap_pop(heap):
    result = heap[0]
    last = heap.pop()
    if heap:
        i = 0
        while i * 2 + 1 < len(heap):
            child = i * 2 + 1
            if child + 1 < len(heap) and heap[child + 1] < heap[child]:
                child += 1
            if last <= heap[child]:
                break
            heap[i] = heap[child]
            i = child
        heap[i] = last
    return result


def dijkstra(seed, skewed=False):
    n = 128
    offsets = [0]
    edges, weights = [], []
    for node in range(n):
        degree = 9 if (skewed and node % 8 == 0) else 5
        for k in range(1, degree):
            edges.append((node + k * 17) % n)
            w = 1 + (seed + node * 13 + k * 7) % (251 if skewed else 97)
            weights.append(w)
        offsets.append(len(edges))
    dist = [1 << 60] * n
    dist[0] = 0
    heap = [(0, 0)]
    while heap:
        cost, node = heap_pop(heap)
        if cost != dist[node]:
            continue
        for idx in range(offsets[node], offsets[node + 1]):
            target = edges[idx]
            candidate = cost + weights[idx]
            if candidate < dist[target]:
                dist[target] = candidate
                heap_push(heap, (candidate, target))
    return tuple(dist)


def prepare(case, seed):
    name = case.workload
    if name == 'crown_v7_pipeline':
        return lambda seq: crown(seed + seq)
    if name.startswith('json_recursive_parser'):
        mode = 'deep' if name.endswith('deep') else ('escaped' if name.endswith('escaped') else 'base')
        return lambda seq: json_parser(seed + seq, mode)
    if name.startswith('tessera_keyed_sort'):
        mode = 'ties' if name.endswith('ties') else ('skewed' if name.endswith('skewed') else 'base')
        return lambda seq: keyed_sort(seed + seq, mode)
    if name.startswith('binary_vlq_smf_codec'):
        n_tracks = 6 if name.endswith('dense') else 3
        steps = 510 if name.endswith('long') else 255
        base = _build_synthetic_smf(seed, n_tracks=n_tracks, steps=steps)
        return lambda seq: run_midi_smf_roundtrip(_patch_smf_mpq(base, seq))
    return lambda seq: dijkstra(seed + seq, skewed=name.endswith('skewed'))


def prepare_cpp(case, seed, peer):
    if case.number == 63:
        return lambda seq: peer.tessera_keyed_sort(seed + seq)
    if case.number == 64:
        base = _build_synthetic_smf(seed)
        return lambda seq: tuple(peer.midi_smf_roundtrip(_patch_smf_mpq(base, seq)))
    return lambda seq: tuple(peer.csr_graph_dijkstra(seed + seq))


def hot_targets(case, target):
    """Return explicit hot Python functions executed by realworld_composites cases."""
    name = case.workload
    if name == 'crown_v7_pipeline':
        return (crown, Point.__init__)
    if name.startswith('json_recursive_parser'):
        return (json_parser, _fold_awfy_json_value)
    if name.startswith('tessera_keyed_sort'):
        return (keyed_sort, _fold_order_tags, PlainOrder.__init__)
    if name.startswith('binary_vlq_smf_codec'):
        return (run_midi_smf_roundtrip, _patch_smf_mpq)
    return (dijkstra, heap_push, heap_pop)


def verify(case, before, after, capabilities):
    if case.number == 61 and capabilities.slice_enabled('object_layout_sroa'):
        assert after['virt_allocs_elided'] >= 1
