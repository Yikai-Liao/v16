# SPDX-License-Identifier: MIT
from dataclasses import dataclass


class Plain:
    def __init__(self, x, y=None):
        self.x, self.y = x, y


@dataclass(slots=True)
class Vec2:
    x: float
    y: float


class Property:
    def __init__(self, x):
        self._x = x

    @property
    def x(self):
        return self._x

    @x.setter
    def x(self, value):
        self._x = value


def chain(seed):
    head = None
    for i in range(256):
        head = Plain(seed + i, head)
    acc = 0
    while head is not None:
        acc += head.x
        head = head.y
    return acc


def slotted(seed):
    point = Vec2(seed * 0.125, 0.5)
    for i in range(256):
        point.x += point.y
        point.y = i * 0.125
    return point.x, point.y


def virtual(seed, escape):
    acc = 0.0
    escaped = []
    for i in range(256):
        point = Vec2((seed + i) * 0.125, i * 0.25)
        alias = point
        acc += point.x * point.x + point.y * point.y
        if escape and i % 200 == 0:
            escaped.append((point, alias))
    assert all(a is b for a, b in escaped)
    return (acc, len(escaped)) if escape else acc


def properties(seed):
    obj = Property(seed)
    for i in range(256):
        obj.x = obj.x + i
    return obj.x


def optional(seed):
    xs = [Plain(seed + i) if i % 3 else None for i in range(256)]
    acc = 0
    for obj in xs:
        if obj is not None:
            acc += obj.x
    return acc


def comprehension(seed):
    return sum([y * y for x in range(32) for y in [seed + x, seed - x]])


class LeftSlots:
    __slots__ = ('a',)
    def __init__(self, a):
        self.a = a


class RightSlots:
    __slots__ = ()
    def scale(self, k):
        return k * 3


class CombinedSlots(LeftSlots, RightSlots):
    __slots__ = ('b',)
    def __init__(self, a, b):
        super().__init__(a)
        self.b = b


class FallbackGetattr:
    def __init__(self, base):
        self.base = base
    def __getattr__(self, name):
        return self.base + len(name)


class NonDataDesc:
    def __get__(self, obj, owner=None):
        return 0 if obj is None else obj._v + 7


class PublicPeerHolder:
    val = NonDataDesc()
    def __init__(self, v):
        self._v = v


@dataclass(slots=True)
class Seg2:
    p: Vec2
    q: Vec2


@dataclass(slots=True)
class Box2:
    seg: Seg2
    weight: float


def split_to_combined(seed):
    objs = [Plain(seed + i, i) for i in range(128)]
    acc = 0
    for i, obj in enumerate(objs):
        if i & 7 == 7:
            setattr(obj, f'dyn_{i & 3}', seed + i)
        acc += obj.x + obj.y + getattr(obj, f'dyn_{i & 3}', 0)
    return acc


def del_attr_loop(seed):
    obj = Plain(seed, seed + 1)
    acc = 0
    for i in range(128):
        acc += obj.x + obj.y
        del obj.y
        obj.y = seed + i + 2
    return acc


def mi_slots_loop(seed):
    item = CombinedSlots(seed, 5)
    acc = 0
    for i in range(256):
        item.a += item.scale(i & 7)
        item.b = (item.b + i) & 1023
        acc += item.a + item.b
    return acc


def custom_getattr_loop(seed):
    obj = FallbackGetattr(seed)
    acc = 0
    for i in range(256):
        acc += obj.base + obj.missing_field + i
    return acc


def deep_nested_virt(seed):
    acc = 0.0
    for i in range(256):
        box = Box2(Seg2(Vec2((seed + i) * 0.125, i * 0.25), Vec2(i * 0.5, 1.5)), 2.0)
        acc += (box.seg.p.x + box.seg.q.x) * box.weight + box.seg.p.y
    return acc


def inline_values_overflow(seed):
    obj = Plain(seed, 0)
    for k in range(40):
        setattr(obj, f'f{k}', seed + k)
    acc = 0
    for i in range(64):
        acc += obj.f0 + obj.f19 + obj.f39 + i
    return acc


def public_fallback_loop(seed):
    holder = PublicPeerHolder(seed)
    acc = 0
    for i in range(256):
        holder._v = seed + i
        acc += getattr(holder, 'val')
    return acc


def prepare(case, seed):
    table = {
        'plain_split_dict_chain': chain,
        'slotted_dataclass': slotted,
        'optional_none_narrow': optional,
        'property_descriptor': properties,
        'comprehension_2level_deforest': comprehension,
        'split_to_combined_dk_deopt': split_to_combined,
        'del_attr_survival': del_attr_loop,
        'multiple_inheritance_slots': mi_slots_loop,
        'custom_getattr_reject_guard': custom_getattr_loop,
        'deep_nested_virt_struct': deep_nested_virt,
        'dict_inline_values_overflow': inline_values_overflow,
        'public_fallback_peer_ratio': public_fallback_loop,
    }
    if case.workload in table:
        fn = table[case.workload]
        return lambda seq: fn(seed + seq)
    if case.workload not in ('virtual_obj_zero_escape', 'virtual_obj_cold_escape_alias'):
        raise KeyError(case.workload)
    return lambda seq: virtual(seed + seq, case.workload == 'virtual_obj_cold_escape_alias')


def prepare_cpp(case, seed, peer):
    fn = getattr(peer, case.workload)
    return lambda seq: fn(seed + seq)


def verify(case, before, after, capabilities):
    if case.number in (21, 20) and (case.number == 21 or capabilities.island and capabilities.abi == 'gil'):
        import v16
        fn = chain if case.number == 20 else slotted
        metrics = v16.inspect(fn).get('compile_metrics') or {}
        assert metrics.get('guards_in_loop', 0) == 0, metrics
    if case.number in (24, 25) and capabilities.slice_enabled('object_layout_sroa'):
        assert after['virt_allocs_elided'] >= 1
    if case.number == 24 and capabilities.slice_enabled('object_layout_sroa'):
        assert after['virt_commits_emitted'] == 0
