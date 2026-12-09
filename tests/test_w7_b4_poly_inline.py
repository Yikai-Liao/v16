# SPDX-License-Identifier: MIT
"""Wave 7 Stage B4: runtime MethPicSite Top-2 polymorphic inlining, OR-guard dedup & list FOR_ITER."""

from __future__ import annotations

import gc
import time
import unittest

import v16


class _OpenBase:
    def __init__(actor, weight):
        actor.weight = weight

    def shared_gain(actor, delta):
        return actor.weight + delta


class _HotAlpha(_OpenBase):
    def compute(actor, pkt, state):
        return ((state ^ pkt) + actor.weight) & 0xFFFFF


class _HotBeta(_OpenBase):
    def compute(actor, pkt, state):
        return ((state * 3 + pkt) + actor.weight) & 0xFFFFF


class _ColdGamma(_OpenBase):
    def compute(actor, pkt, state):
        return (state + pkt * 5 + actor.weight) & 0xFFFFF


class _ColdDelta(_OpenBase):
    def compute(actor, pkt, state):
        return (state ^ (pkt * 7) ^ actor.weight) & 0xFFFFF


class _ColdEpsilon(_OpenBase):
    def compute(actor, pkt, state):
        return ((state + actor.weight) ^ (pkt + 11)) & 0xFFFFF


def _run_open_world_5sub(items, rounds):
    acc = 17
    for r in range(rounds):
        pkt = (r * 13 + 7) & 0xFFFF
        for elem in items:
            acc = elem.compute(pkt, acc)
            acc = (acc + elem.shared_gain(3)) & 0xFFFFF
    return acc


def _python_ref(items, rounds):
    with v16.disabled():
        return _run_open_world_5sub(items, rounds)


class TestW7B4PolyInline(unittest.TestCase):
    def setUp(self):
        v16.disable()

    def tearDown(self):
        v16.disable()

    def test_open_world_5_subclasses_top2_and_or_dedup(self):
        # Cold subclasses placed first so naive first-seen 2-type caches would pick the wrong pair;
        # HotAlpha + HotBeta account for 90% (90 / 100) of dynamic calls, with zero type annotations
        # and receiver parameter named `actor` rather than `self`.
        items = (
            [_ColdGamma(3), _ColdDelta(5), _ColdEpsilon(7)]
            + [_HotAlpha(11), _HotBeta(13)] * 45
            + [_ColdGamma(17), _ColdDelta(19), _ColdEpsilon(23), _ColdGamma(29), _ColdDelta(31)]
            + [_ColdEpsilon(37), _ColdGamma(41)]
        )
        self.assertEqual(len(items), 100)
        expected = _python_ref(items, 12)

        v16.enable(warmup=2)
        for _ in range(4):
            self.assertEqual(_run_open_world_5sub(items, 4), _python_ref(items, 4))
        st_before = v16.stats()
        got = _run_open_world_5sub(items, 12)
        st_after = v16.stats()
        rep = v16.inspect(_run_open_world_5sub)

        self.assertEqual(got, expected)
        self.assertTrue(rep["compiled"] and rep["active"])
        self.assertEqual(st_after["bailouts"], st_before["bailouts"])

        inlined = [
            e["kernel"]
            for e in rep["lowered_intrinsics"]
            if e["kind"] == "inline_py_func"
        ]
        self.assertTrue(any("_HotAlpha.compute" in d for d in inlined), inlined)
        self.assertTrue(any("_HotBeta.compute" in d for d in inlined), inlined)
        # Shared inherited base method `_OpenBase.shared_gain` must be OR-guard deduplicated (inlined once)!
        shared_cnt = sum(1 for d in inlined if "_OpenBase.shared_gain" in d)
        self.assertEqual(shared_cnt, 1, (shared_cnt, inlined))
        self.assertLess(rep["code_bytes"], 13000)

        # Instance-dict method shadowing must preserve exact Python semantics without crashing.
        items[4].compute = lambda pkt, state: (state + pkt + 999) & 0xFFFFF
        for _ in range(4):
            self.assertEqual(_run_open_world_5sub(items, 6), _python_ref(items, 6))

    def test_shared_method_override_invalidation(self):
        class BaseNode:
            def __init__(node, v):
                node.v = v

            def step(node, x):
                return node.v + x

        class SubA(BaseNode):
            pass

        class SubB(BaseNode):
            pass

        class SubC(BaseNode):
            pass

        def eval_nodes(seq):
            s = 0
            for n in seq:
                s += n.step(2)
            return s

        nodes = [SubA(1), SubB(2), SubC(3)] * 20
        v16.enable(warmup=2)
        for _ in range(5):
            self.assertEqual(eval_nodes(nodes), 240)
        rep = v16.inspect(eval_nodes)
        inlined = [
            e["kernel"]
            for e in rep["lowered_intrinsics"]
            if e["kind"] == "inline_py_func" and "BaseNode.step" in e["kernel"]
        ]
        self.assertEqual(len(inlined), 1, rep["lowered_intrinsics"])

        # Dynamically override `step` on SubB after compilation: type-version guard/watcher catches it.
        SubB.step = lambda node, x: node.v * 10 + x
        self.assertEqual(eval_nodes(nodes), (3 + 22 + 5) * 20)

    def test_for_iter_list_realloc_pop_and_refcount_safety(self):
        dropped = []

        class Box:
            def __init__(box, val):
                box.val = val

            def __del__(box):
                dropped.append(box.val)

        def iter_grow_and_shrink(seq, limit):
            total = 0
            for item in seq:
                total += item.val
                if item.val < limit:
                    # Forces multiple `PyListObject::ob_item` reallocs mid-iteration!
                    seq.append(Box(item.val + 100))
                elif item.val >= 150 and len(seq) > limit:
                    seq.pop()
            return total

        ref_list = [Box(i) for i in range(1, 25)]
        exp = iter_grow_and_shrink(ref_list, 20)
        del ref_list
        gc.collect()
        dropped.clear()

        v16.enable(warmup=2)
        for _ in range(5):
            cur = [Box(i) for i in range(1, 25)]
            self.assertEqual(iter_grow_and_shrink(cur, 20), exp)
            del cur
        gc.collect()
        self.assertEqual(len(dropped), 5 * 43)

        # Non-list iterable passed after FOR_ITER_LIST warmup must fall back cleanly.
        tup = tuple(Box(i) for i in range(50, 56))
        self.assertEqual(iter_grow_and_shrink(tup, 0), sum(range(50, 56)))

    def test_open_world_top2_speedup_sanity(self):
        def hot_loop(items, rounds):
            acc = 17
            for r in range(rounds):
                pkt = (r * 13 + 7) & 0xFFFF
                for elem in items:
                    acc = elem.compute(pkt, acc)
                    acc = (acc + elem.shared_gain(3)) & 0xFFFFF
            return acc

        items = (
            [_ColdGamma(3), _ColdDelta(5)]
            + [_HotAlpha(11), _HotBeta(13)] * 45
            + [_ColdEpsilon(7), _ColdGamma(17), _ColdDelta(19), _ColdEpsilon(23)]
            + [_ColdGamma(29), _ColdDelta(31), _ColdEpsilon(37), _ColdGamma(41)]
        )
        hot_loop(items, 30)
        t0 = time.perf_counter()
        py_res = hot_loop(items, 300)
        py_dt = time.perf_counter() - t0

        v16.enable(warmup=2)
        for _ in range(4):
            hot_loop(items, 10)
        hot_loop(items, 30)
        t1 = time.perf_counter()
        jit_res = hot_loop(items, 300)
        jit_dt = time.perf_counter() - t1

        self.assertEqual(jit_res, py_res)
        self.assertLess(jit_dt, py_dt)


if __name__ == "__main__":
    unittest.main()
