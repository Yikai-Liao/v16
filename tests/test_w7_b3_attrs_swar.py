# SPDX-License-Identifier: MIT
"""Wave 7 Stage B3 adversarial & anti-narrowing oracle tests.

Covers:
1. Unannotated & non-`self` receiver post-side-effect (`!can_bail()`) `SwarSlot`
   `Float64` / `Int64` (including multi-word `+-2^40..2^62`) / `Bool` / `None`
   unboxed loads and stores (`MaybeF64` + immortal `rc32 < 0` vs mortal `PyObj`
   refcount conservation).
2. 8-slot basic-block Shape-Guard CSE across >8 objects (eviction), `PySlot`
   loop-reassigned locals, short-circuit `and`/`or` non-dominating branches, and
   mid-expression custom operator `__sub__` mutating `obj.__class__`.
3. 1-entry inline `AttrPicSite::fast_i16_*` `MANAGED_DICT_OFF` safety upon
   `obj.__dict__` materialization, mid-loop `__class__` swap, dynamic
   `@property` override, `del obj.x` `AttributeError` parity, CPython 3.15 lazy
   `dk_version` `InlineNegCache` method guards, and `T | None` nullable hints.
"""

from __future__ import annotations

import gc
import sys
import unittest
from typing import Optional

import v16
from v16 import _v16


class TestW7B3AttrsSwar(unittest.TestCase):
    def test_unannotated_post_side_effect_swar_scalars_and_multiword_int(self) -> None:
        class ParticleBox:
            def __init__(this_obj, px, py, count, active):
                this_obj.px = px
                this_obj.py = py
                this_obj.count = count
                this_obj.active = active

            def step_with_custom_receiver(this_obj, dx, dy, delta_i):
                this_obj.px = this_obj.px + dx * 0.5
                this_obj.py = this_obj.py - dy * 0.25
                this_obj.count = this_obj.count + delta_i
                this_obj.active = not this_obj.active
                return this_obj.px + this_obj.py

        _v16._swar_register_type(ParticleBox, ("px", "py", "count", "active"), False)

        @v16.jit(warmup=1)
        def simulate(items, rounds):
            sink = []
            acc = 0.0
            big_pos = (1 << 40) + 7
            big_neg = -((1 << 50) + 9)
            for r in range(rounds):
                sink.append(r & 3)  # side effect -> !can_bail()
                for item in items:
                    d = big_pos if (r & 1) == 0 else big_neg
                    acc = acc + item.step_with_custom_receiver(1.25, 0.75, d)
                    if item.active:
                        item.px = item.px + 0.125
                    else:
                        item.py = item.py - 0.125
                    acc = acc + float(item.count & 255)
            return acc, len(sink), [(x.px, x.py, x.count, x.active) for x in items]

        def make_items():
            return [
                ParticleBox(1.5, -2.0, (1 << 42) + 3, True),
                ParticleBox(-0.5, 4.25, -((1 << 45) + 11), False),
                ParticleBox(3.0, 1.0, (1 << 60) - 5, True),
            ]

        with v16.disabled():
            exp = simulate(make_items(), 12)
        for _ in range(4):
            got = simulate(make_items(), 12)
            self.assertEqual(got, exp)

    def test_swar_immortal_vs_mortal_pyobj_overwrite_refcount_conservation(self) -> None:
        class Holder:
            def __init__(self, slot_a, slot_b):
                self.slot_a = slot_a
                self.slot_b = slot_b

        _v16._swar_register_type(Holder, ("slot_a", "slot_b"), False)

        class MortalPayload:
            def __init__(self, tag: int):
                self.tag = tag

        @v16.jit(warmup=1)
        def overwrite_slots(h, payloads, n: int):
            log = []
            for i in range(n):
                log.append(i)
                h.slot_a = payloads[i % len(payloads)]
                h.slot_b = True if (i & 1) == 0 else False
                h.slot_a = 3.5 + float(i)
                h.slot_a = None
                h.slot_a = (1 << 44) + i
                h.slot_a = payloads[(i + 1) % len(payloads)]
                h.slot_a = 1.25 * float(i + 1)
            return h.slot_a, h.slot_b, len(log)

        p0 = MortalPayload(10)
        p1 = MortalPayload(20)
        payloads = [p0, p1]
        gc.collect()
        rc0_before = sys.getrefcount(p0)
        rc1_before = sys.getrefcount(p1)

        h_ref = Holder(p0, True)
        with v16.disabled():
            exp = overwrite_slots(h_ref, payloads, 40)
        del h_ref

        for _ in range(5):
            h_jit = Holder(p0, True)
            got = overwrite_slots(h_jit, payloads, 40)
            self.assertEqual(got, exp)
            self.assertIsInstance(h_jit.slot_b, bool)
            del h_jit

        gc.collect()
        self.assertEqual(sys.getrefcount(p0), rc0_before)
        self.assertEqual(sys.getrefcount(p1), rc1_before)

    def test_8slot_shape_cse_eviction_pyslot_rebind_and_short_circuit_dominance(self) -> None:
        class Vec4:
            def __init__(self, a: float, b: float, c: float, d: float):
                self.a = a
                self.b = b
                self.c = c
                self.d = d

        _v16._swar_register_type(Vec4, ("a", "b", "c", "d"), False)

        @v16.jit(warmup=1)
        def ten_objects_and_branch(o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, flag: int) -> float:
            trace = [flag]
            # >8 distinct objects in one basic block exercises 8-slot round-robin eviction.
            s = (
                (o0.a + o0.b + o0.c + o0.d)
                + (o1.a + o1.b + o1.c + o1.d)
                + (o2.a + o2.b + o2.c + o2.d)
                + (o3.a + o3.b + o3.c + o3.d)
                + (o4.a + o4.b + o4.c + o4.d)
                + (o5.a + o5.b + o5.c + o5.d)
                + (o6.a + o6.b + o6.c + o6.d)
                + (o7.a + o7.b + o7.c + o7.d)
                + (o8.a + o8.b + o8.c + o8.d)
                + (o9.a + o9.b + o9.c + o9.d)
            )
            # Non-dominating short-circuit branch: when flag == 0, `o9.a` inside `and` is skipped!
            extra = (flag and (o9.a + o9.b)) or 0.0
            s = s + float(extra) + o9.c + o9.d + float(len(trace))
            # Loop-reassigned PySlot local swap (`cur = o1` mid-block) must evict stale PySlot CSE.
            cur = o0
            for i in range(4):
                cur.a = cur.a + 0.5
                cur.b = cur.b + 0.25
                cur = o1 if (i & 1) == 0 else o0
                s = s + cur.a + cur.b
            return s

        def mk10():
            return [Vec4(float(i), float(i) + 0.5, float(i) + 1.0, float(i) + 1.5) for i in range(10)]

        for flg in (0, 1, 0, 1):
            ref_objs = mk10()
            jit_objs = mk10()
            with v16.disabled():
                exp = ten_objects_and_branch(*ref_objs, flg)
            got = ten_objects_and_branch(*jit_objs, flg)
            self.assertEqual(got, exp)
            self.assertEqual([(v.a, v.b, v.c, v.d) for v in jit_objs],
                             [(v.a, v.b, v.c, v.d) for v in ref_objs])

    def test_dynamic_class_swap_property_delattr_dict_materialization_and_evil_binop(self) -> None:
        class FastBody:
            def __init__(self, x: float, y: float):
                self.x = x
                self.y = y

        class AltBody:
            def __init__(self, x: float, y: float):
                self.x = x
                self._y = y

            @property
            def y(self) -> float:
                return self._y * 10.0

            @y.setter
            def y(self, v: float) -> None:
                self._y = v

        _v16._swar_register_type(FastBody, ("x", "y"), False)
        _v16._swar_register_type(AltBody, ("x", "_y"), False)

        class EvilDelta:
            def __init__(self, target, new_cls):
                self.target = target
                self.new_cls = new_cls

            def __radd__(self, lhs: float) -> float:
                self.target.__class__ = self.new_cls
                self.target.x = 100.0
                self.target.y = 200.0
                return lhs + 1.0

        @v16.jit(warmup=1)
        def mutate_mid_expr(b, delta):
            seen = [1]
            # `b.x` guards FastBody; `b.x + delta` takes cold binop fallback that swaps `b.__class__`!
            # Subsequent `b.y` MUST re-guard (`ok_vreg = 0` patched after cold call) and read AltBody!
            nx = b.x + delta
            ny = b.y + float(len(seen))
            b.x = nx
            b.y = ny
            return b.x, b.y

        fb1 = FastBody(2.0, 3.0)
        self.assertEqual(mutate_mid_expr(fb1, 5.0), (7.0, 4.0))
        self.assertEqual(mutate_mid_expr(fb1, 5.0), (12.0, 5.0))

        fb_ref = FastBody(2.0, 3.0)
        fb_jit = FastBody(2.0, 3.0)
        with v16.disabled():
            exp_evil = mutate_mid_expr(fb_ref, EvilDelta(fb_ref, AltBody))
        got_evil = mutate_mid_expr(fb_jit, EvilDelta(fb_jit, AltBody))
        self.assertEqual(got_evil, exp_evil)
        self.assertIs(type(fb_jit), AltBody)

        # 1-entry inline AttrPicSite::fast_i16_* regular Python class + dict materialization & delattr
        class PlainInline:
            def __init__(self, u, v):
                self.u = u
                self.v = v

            def bump(self, d: int) -> int:
                return self.u + self.v + d

        @v16.jit(warmup=1)
        def read_plain_poly(objs):
            out = 0
            for o in objs:
                out = out + o.u + o.v + o.bump(1)
            return out

        p_a = PlainInline(10, 20)
        p_b = PlainInline(30, 40)
        for _ in range(3):
            self.assertEqual(read_plain_poly([p_a, p_b]), (10 + 20 + 31) + (30 + 40 + 71))

        # Materialize managed `__dict__` + add extra keys (triggers CPython 3.15 dk_version / split->combined)
        d_b = p_b.__dict__
        d_b["extra_key_1"] = 999
        d_b["u"] = 300
        self.assertEqual(read_plain_poly([p_a, p_b]), (10 + 20 + 31) + (300 + 40 + 341))

        # Dynamic @property added on class after JIT compilation
        PlainInline.u = property(lambda self: 5000)  # type: ignore[assignment]
        with v16.disabled():
            exp_prop = read_plain_poly([p_a, p_b])
        self.assertEqual(read_plain_poly([p_a, p_b]), exp_prop)
        del PlainInline.u  # type: ignore[attr-defined]

        # `del p_a.v` must raise AttributeError identically to CPython
        del p_a.v
        with self.assertRaises(AttributeError):
            read_plain_poly([p_a])

    def test_nullable_union_attr_hints_do_not_false_bail_or_crash_on_none(self) -> None:
        class LinkedNode:
            val: float | None
            nxt: Optional[LinkedNode]

            def __init__(self, val: float | None, nxt: Optional[LinkedNode] = None):
                self.val = val
                self.nxt = nxt

        _v16._swar_register_type(LinkedNode, ("val", "nxt"), False)

        @v16.jit(warmup=1)
        def sum_chain(head: LinkedNode) -> float:
            acc = 0.0
            cur: Optional[LinkedNode] = head
            while cur is not None:
                v = cur.val
                if v is not None:
                    acc = acc + v
                cur = cur.nxt
            return acc

        chain = LinkedNode(1.5, LinkedNode(None, LinkedNode(3.25, None)))
        with v16.disabled():
            exp = sum_chain(chain)
        for _ in range(4):
            self.assertEqual(sum_chain(chain), exp)


if __name__ == "__main__":
    unittest.main()
