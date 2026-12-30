# SPDX-License-Identifier: MIT
from enum import StrEnum

GLOBAL_VALUE = 17
UNRELATED = 0


def stack(seed):
    values = [seed]
    acc = 0
    for i in range(256):
        values.append(seed + i)
        acc += values[-1] + values[0]
        values.pop()
    return acc


def records(seed):
    values = [(seed + i, str(i), i * 0.125) for i in range(10000)]
    acc = 0.0
    for a, b, c in values:
        acc += a + len(b) + c
    return acc


def watched(seed):
    global UNRELATED
    local = {}
    acc = 0
    for i in range(256):
        UNRELATED = seed + i
        local[str(i)] = GLOBAL_VALUE + seed + i
        acc += local[str(i)]
        del local[str(i)]
    return acc


def combinator(seed):
    xs = list(range(seed, seed + 256))
    return sum(i + x * y for i, (x, y) in enumerate(zip(xs, reversed(xs))))


def bitstream(seed):
    source = bytes((seed + i * 13) & 255 for i in range(1024))
    dest = bytearray(len(source))
    for i in range(len(source)):
        dest[i] = ((source[i] << 1) | (source[i] >> 7)) & 255
    return bytes(dest)


def unicode_scan(seed, alphabet):
    text = ''.join(alphabet[(seed + i) % len(alphabet)] for i in range(1024))
    return sum(ord(x) for x in text), text[seed % 17::3]


from dataclasses import dataclass


class FunnelKey:
    __slots__ = ('value',)
    def __init__(self, value):
        self.value = value
    def __hash__(self):
        return self.value & 7
    def __eq__(self, other):
        return isinstance(other, FunnelKey) and self.value == other.value


@dataclass(frozen=True)
class FrozenRecord:
    tag: int
    lane: str


def collision_funnel(seed):
    table = {FunnelKey(seed + i): (seed + i) * 3 + 1 for i in range(128)}
    return sum(table[FunnelKey(seed + i)] for i in range(128))


def bytearray_resize(seed):
    buf = bytearray((seed + i) & 255 for i in range(128))
    acc = 0
    for i in range(128):
        buf.append((seed + i * 7) & 255)
        acc += buf[0] + buf.pop()
    buf[::2] = bytes((b ^ 0x5A) for b in buf[::2])
    return acc, bytes(buf)


def dict_items_loop(seed):
    mapping = {f'k{i}': seed + i * 5 for i in range(128)}
    acc = 0
    for key, val in mapping.items():
        acc += len(key) + val
    return acc


def frozen_dc_hash(seed):
    records_map = {FrozenRecord(seed + i, 'a' if i & 1 else 'b'): i for i in range(128)}
    return sum(records_map[FrozenRecord(seed + i, 'a' if i & 1 else 'b')] + seed for i in range(128))


def prepare(case, seed):
    table = {
        'list_indexed_stack': stack,
        'tuple_unpack_records': records,
        'dict_watched_and_churn': watched,
        'combinator_enumerate_zip': combinator,
        'bytes_bytearray_bitstream': bitstream,
        'dict_collision_funnel': collision_funnel,
        'bytearray_resize_guard': bytearray_resize,
        'dict_items_view_loop': dict_items_loop,
        'frozen_dataclass_hash': frozen_dc_hash,
    }
    if case.workload in table:
        fn = table[case.workload]
        return lambda seq: fn(seed + seq)
    if case.workload == 'set_membership_dedup':
        return lambda seq: sorted(set(((seed + seq) * 131 + i * i) % 521 for i in range(512)))
    if case.workload == 'list_negative_slice_step':
        return lambda seq: list(range(seed + seq, seed + seq + 64))[-1::-3]
    alphabets = {
        'unicode_ascii_utf8': 'abcdef012345éß',
        'ucs2_bmp_scan': 'αβγδεζηθ中文漢字',
        'ucs4_emoji_scan': '😀🚀🧬🦀🐍🔥⚡🌊',
    }
    alphabet = alphabets[case.workload]
    return lambda seq: unicode_scan(seed + seq, alphabet)


def prepare_cpp(case, seed, peer):
    return lambda seq: peer.bytes_bytearray_bitstream(seed + seq)


def verify(case, before, after, capabilities):
    if case.number == 27 and capabilities.slice_enabled('container_bytes_str'):
        assert after['rc_ops_elided'] > after['rc_ops_survived']
    if case.number in (28, 31) and capabilities.slice_enabled('container_bytes_str'):
        assert after['guards_hoisted_licm'] >= 1
