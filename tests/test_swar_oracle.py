"""Differential Oracle #3: 48 B SWAR_UNIFIED_RC, CacheIR-Lite IcRecipe,
ZJIT N=4 Warmup Micro-Profile / PolySiteTable, and Luau trusted_hint_mask.

Adversarially compares V16 SWAR_UNIFIED_RC + IcRecipe + PIC execution against
Stock CPython across:
  - 48 B unified ABI layout and 30-slot boundary / 31-slot fallback;
  - vars(o), o.__dict__ read/mutate/replace/delete error parity;
  - setattr/delattr (Int64, Float64 IEEE-754 bits, big int, bool, PyObj,
    dynamic attrs, object.__setattr__ INLINE_DIRTY_DICT 3-phase merge);
  - o.__class__ = Other (SWAR-to-SWAR different slot counts & SWAR-to-NonSwar);
  - copy.copy, copy.deepcopy, pickle.dumps/loads (all protocols), subclasses,
    and pre-existing stock instances;
  - gc.collect() cyclic GC collection, pure-scalar untracked birth -> tracked
    transition on PyObject_IS_GC store, deep 1,500-node iterative dealloc,
    and exact sys.getrefcount invariance;
  - shadowed instance methods (o.m = lambda ...), dynamic @property, and
    custom __getattribute__;
  - unified IcRecipe opcode stream & 3-way LOAD_METHOD + 8-way polymorphic PIC;
  - Luau per-param trusted_hint_mask isolation + ZJIT N=4 / PolySiteTable;
  - multi-threaded concurrent read/write + materialization stress.
"""

import copy
import gc
import math
import pickle
import struct
import sys
import threading
import unittest
import weakref

import v16
from v16 import _v16


def _f64_bits(x: float) -> bytes:
    assert isinstance(x, float)
    return struct.pack("!d", x)


# ---------------------------------------------------------------------------
# Module-level classes for pickle / copy / __class__ / SWAR differential tests
# ---------------------------------------------------------------------------
class _StockPoint:
    def __init__(self, x=0, y=0.0, tag="init"):
        self.x = x
        self.y = y
        self.tag = tag

    def score(self, bias: int) -> float:
        return float(self.x + bias) + self.y


class _SwarPoint:
    def __init__(self, x=0, y=0.0, tag="init"):
        self.x = x
        self.y = y
        self.tag = tag

    def score(self, bias: int) -> float:
        return float(self.x + bias) + self.y


class _SwarPointSub(_SwarPoint):
    def extra_score(self) -> float:
        return self.score(10)


class _SwarSmallA:
    def __init__(self, a=1, b=2.5):
        self.a = a
        self.b = b


class _SwarWideB:
    def __init__(self):
        self.a = 0
        self.b = 0.0
        self.c = 0
        self.d = 0
        self.e = 0
        self.f = 0
        self.g = 0
        self.h = 0
        self.i = 0
        self.j = 0
        self.k = 0
        self.l = 0


class _NonSwarPlain:
    def __init__(self, a=1, b=2.5):
        self.a = a
        self.b = b


class _SwarEmptyInit:
    pass


# Register module-level SWAR test classes (after creating one pre-existing stock instance!)
_PREEXISTING_STOCK_POINT = _SwarPoint(7, 1.5, "preexisting")

assert _v16._swar_register_type(_SwarPoint, ("x", "y", "tag"), False)
assert _v16._swar_register_type(_SwarSmallA, ("a", "b"), False)
assert _v16._swar_register_type(
    _SwarWideB, ("a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"), False
)
assert _v16._swar_register_type(_SwarEmptyInit, ("u", "v"), False)


class TestSwarAndIcRecipeOracle(unittest.TestCase):
    def setUp(self) -> None:
        v16.disable()

    def tearDown(self) -> None:
        v16.disable()

    # ------------------------------------------------------------------
    # 1. ABI Layout & 30-Slot Boundary / 31-Slot Fallback
    # ------------------------------------------------------------------
    def test_abi_layout_and_slot_boundaries(self) -> None:
        abi = _v16._abi_layout()
        self.assertEqual(abi["swar_prefix_bytes"], 48)
        self.assertEqual(abi["swar_header_offset"], 48)
        self.assertEqual(abi["swar_slot_tags_offset"], 56)
        self.assertEqual(abi["swar_raw_slots_offset"], 64)
        self.assertEqual(abi["swar_max_slots"], 30)

        # 0 slots must be rejected cleanly
        class ZeroSlots:
            pass

        self.assertFalse(_v16._swar_register_type(ZeroSlots, (), False))

        # 30 slots (exact CPython SHARED_KEYS_MAX_SIZE boundary) must succeed!
        names30 = tuple(f"s{i}" for i in range(30))

        class Slots30:
            pass

        # Warm one instance before registration so CPython grows ht_cached_keys to 30
        # (_PyInlineValuesSize(Slots30) == 280 >= 16 + 30*8 on 3.15t as well as GIL 3.15!).
        warm30 = Slots30()
        for nm in names30:
            setattr(warm30, nm, 0)
        del warm30

        self.assertTrue(_v16._swar_register_type(Slots30, names30, False))
        o30 = Slots30()
        for i, nm in enumerate(names30):
            if i % 3 == 0:
                setattr(o30, nm, i * 100 - 500)
            elif i % 3 == 1:
                setattr(o30, nm, float(i) * 0.25)
            else:
                setattr(o30, nm, f"val_{i}")
        info30 = _v16._swar_inspect_obj(o30)
        self.assertTrue(info30["is_swar_instance"])
        self.assertTrue(info30["inline_active"])
        self.assertEqual(info30["num_slots"], 30)
        self.assertEqual(info30["dv_embedded"], 0x56)
        self.assertEqual(info30["dv_valid"], 0)
        self.assertGreater(info30["fast_gate"], 0)

        expected = {
            nm: (i * 100 - 500 if i % 3 == 0 else (float(i) * 0.25 if i % 3 == 1 else f"val_{i}"))
            for i, nm in enumerate(names30)
        }
        for nm, val in expected.items():
            self.assertEqual(getattr(o30, nm), val)
        self.assertEqual(vars(o30), expected)
        info30_after = _v16._swar_inspect_obj(o30)
        self.assertFalse(info30_after["inline_active"])
        self.assertTrue(info30_after["has_managed_dict"])
        self.assertEqual(info30_after["fast_gate"], 0)

        # Unwarmed 30-slot class: on 3.15t, dynamic _PyInlineValuesSize guard safely keeps stock
        # layout (0 buffer overflow!); on both builds all 30 attrs stay 100% coherent.
        class Slots30Cold:
            pass

        self.assertTrue(_v16._swar_register_type(Slots30Cold, names30, False))
        o30_cold = Slots30Cold()
        for i, nm in enumerate(names30):
            setattr(o30_cold, nm, i)
        if abi["free_threaded"]:
            self.assertFalse(_v16._swar_inspect_obj(o30_cold)["is_swar_instance"])
        self.assertEqual(vars(o30_cold), {nm: i for i, nm in enumerate(names30)})

        # 31 slots must be rejected cleanly and remain stock CPython!
        names31 = tuple(f"s{i}" for i in range(31))

        class Slots31:
            pass

        self.assertFalse(_v16._swar_register_type(Slots31, names31, False))
        o31 = Slots31()
        for i, nm in enumerate(names31):
            setattr(o31, nm, i)
        self.assertFalse(_v16._swar_inspect_obj(o31)["is_swar_type"])
        self.assertEqual(len(vars(o31)), 31)

    # ------------------------------------------------------------------
    # 2. vars(o), o.__dict__, setattr/delattr, IEEE-754, bool, big int,
    #    and object.__setattr__ INLINE_DIRTY_DICT 3-phase merge
    # ------------------------------------------------------------------
    def test_vars_dict_setattr_delattr_and_dirty_merge(self) -> None:
        s = _StockPoint(42, -0.0, "abc")
        w = _SwarPoint(42, -0.0, "abc")
        info = _v16._swar_inspect_obj(w)
        self.assertTrue(info["is_swar_instance"])
        self.assertTrue(info["inline_active"])
        self.assertFalse(info["has_managed_dict"])

        # Exact IEEE-754 -0.0 and NaN preservation
        self.assertEqual(_f64_bits(w.y), _f64_bits(-0.0))
        w.y = float("nan")
        self.assertTrue(math.isnan(w.y))
        w.y = 2.25
        s.y = 2.25

        # bool must NOT be coerced to int, and >64-bit int must stay exact
        w.x = True
        s.x = True
        self.assertIs(w.x, True)
        self.assertIs(type(w.x), bool)

        big = 1 << 90
        w.x = big
        s.x = big
        self.assertEqual(w.x, s.x)

        # delattr on active SWAR slot + error parity
        del w.tag
        del s.tag
        with self.assertRaises(AttributeError):
            _ = w.tag
        with self.assertRaises(AttributeError):
            del w.tag
        w.tag = "restored"
        s.tag = "restored"
        self.assertEqual(w.tag, s.tag)

        # Bad __dict__ assignments must raise TypeError without corrupting SWAR state
        with self.assertRaises(TypeError):
            w.__dict__ = 123  # type: ignore[assignment]
        with self.assertRaises(TypeError):
            del w.__dict__
        self.assertTrue(_v16._swar_inspect_obj(w)["inline_active"])
        self.assertEqual((w.x, w.y, w.tag), (s.x, s.y, s.tag))

        # vars(w) materializes idempotently and allows in-place mutation
        dw = vars(w)
        ds = vars(s)
        self.assertEqual(dw, ds)
        self.assertIs(dw, w.__dict__)
        self.assertFalse(_v16._swar_inspect_obj(w)["inline_active"])
        dw["x"] = 777
        ds["x"] = 777
        self.assertEqual(w.x, 777)

        # Replacing __dict__ completely
        w.__dict__ = {"x": 10, "y": 3.5, "extra": "ok"}
        self.assertEqual((w.x, w.y, w.extra), (10, 3.5, "ok"))
        with self.assertRaises(AttributeError):
            _ = w.tag

        # INLINE_DIRTY_DICT (object.__setattr__ bypass) + 3-phase CRITICAL_SECTION2 merge
        # override=0 invariant: key written via object.__setattr__ MUST win over stale SWAR slot!
        w2 = _SwarPoint(10, 2.5, "orig")
        self.assertTrue(_v16._swar_inspect_obj(w2)["inline_active"])
        object.__setattr__(w2, "x", 999)
        object.__setattr__(w2, "dyn", "from_bypass")
        self.assertEqual(w2.x, 999)
        self.assertEqual(w2.y, 2.5)
        self.assertEqual(w2.tag, "orig")
        self.assertEqual(w2.dyn, "from_bypass")
        self.assertEqual(vars(w2), {"x": 999, "y": 2.5, "tag": "orig", "dyn": "from_bypass"})

    # ------------------------------------------------------------------
    # 3. o.__class__ = Other (SWAR -> SWAR & SWAR -> NonSwar safety)
    # ------------------------------------------------------------------
    def test_class_reassignment_safety(self) -> None:
        # SWAR (2 slots) -> SWAR (12 slots): must materialize cleanly and free with original num_slots!
        a = _SwarSmallA(11, 3.25)
        self.assertTrue(_v16._swar_inspect_obj(a)["inline_active"])
        a.__class__ = _SwarWideB
        self.assertIs(type(a), _SwarWideB)
        self.assertEqual((a.a, a.b), (11, 3.25))
        a.l = "slot_12_via_dict"
        self.assertEqual(a.l, "slot_12_via_dict")
        self.assertFalse(_v16._swar_inspect_obj(a)["inline_active"])
        del a
        gc.collect()

        # SWAR -> NonSwar: CPython compatible_for_assignment rejects mismatched tp_free safely!
        a2 = _SwarSmallA(22, 4.5)
        with self.assertRaises(TypeError):
            a2.__class__ = _NonSwarPlain
        self.assertIs(type(a2), _SwarSmallA)
        self.assertEqual((a2.a, a2.b), (22, 4.5))

        # NonSwar -> SWAR: must also raise TypeError safely!
        plain = _NonSwarPlain(33, 5.5)
        with self.assertRaises(TypeError):
            plain.__class__ = _SwarSmallA
        self.assertIs(type(plain), _NonSwarPlain)
        self.assertEqual((plain.a, plain.b), (33, 5.5))

    # ------------------------------------------------------------------
    # 4. copy, deepcopy, pickle (all protocols), subclass, pre-existing stock
    # ------------------------------------------------------------------
    def test_copy_deepcopy_pickle_subclass_and_preexisting(self) -> None:
        # Pre-existing stock instance created BEFORE registration must remain 100% functional
        pre = _PREEXISTING_STOCK_POINT
        pre_info = _v16._swar_inspect_obj(pre)
        self.assertTrue(pre_info["is_swar_type"])
        self.assertFalse(pre_info["is_swar_instance"])
        self.assertEqual((pre.x, pre.y, pre.tag, pre.score(3)), (7, 1.5, "preexisting", 11.5))

        # Subclass of SWAR class must stay stock and delegate cleanly
        sub = _SwarPointSub(5, 2.5, "sub")
        self.assertFalse(_v16._swar_inspect_obj(sub)["is_swar_type"])
        self.assertEqual((sub.x, sub.y, sub.tag, sub.extra_score()), (5, 2.5, "sub", 17.5))
        sub_cp = copy.deepcopy(sub)
        self.assertEqual(vars(sub_cp), vars(sub))

        # copy.copy / copy.deepcopy on unmaterialized SWAR instance (uses injected __getstate__)
        orig = _SwarPoint(123, 4.75, [1, 2, {"k": "v"}])
        self.assertTrue(_v16._swar_inspect_obj(orig)["inline_active"])
        c1 = copy.copy(orig)
        self.assertIs(type(c1), _SwarPoint)
        self.assertEqual((c1.x, c1.y, c1.tag), (orig.x, orig.y, orig.tag))
        self.assertIs(c1.tag, orig.tag)

        orig2 = _SwarPoint(456, -8.5, [10, 20])
        self.assertTrue(_v16._swar_inspect_obj(orig2)["inline_active"])
        c2 = copy.deepcopy(orig2)
        self.assertEqual((c2.x, c2.y, c2.tag), (orig2.x, orig2.y, orig2.tag))
        self.assertIsNot(c2.tag, orig2.tag)

        # pickle.dumps / loads across EVERY protocol, for BOTH populated and empty instances
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            p_src = _SwarPoint(99, 1.25, ("a", 2))
            self.assertTrue(_v16._swar_inspect_obj(p_src)["inline_active"])
            blob = pickle.dumps(p_src, protocol=proto)
            p_dst = pickle.loads(blob)
            self.assertIs(type(p_dst), _SwarPoint)
            self.assertEqual((p_dst.x, p_dst.y, p_dst.tag), (99, 1.25, ("a", 2)))

            e_src = _SwarEmptyInit()
            self.assertTrue(_v16._swar_inspect_obj(e_src)["inline_active"])
            e_dst = pickle.loads(pickle.dumps(e_src, protocol=proto))
            self.assertIs(type(e_dst), _SwarEmptyInit)
            self.assertEqual(vars(e_dst), {})

    # ------------------------------------------------------------------
    # 5. GC Cycles, Pure-Scalar Untracked Birth -> Tracked, Iterative Dealloc, Refcounts
    # ------------------------------------------------------------------
    def test_gc_cycles_pure_scalar_birth_deep_chain_and_refcounts(self) -> None:
        class SwarNode:
            def __init__(self, val=0, nxt=None):
                self.val = val
                self.nxt = nxt

        self.assertTrue(_v16._swar_register_type(SwarNode, ("val", "nxt"), False))

        # 5a. Self-cycle + 2-node cycle + mixed container cycle
        a = SwarNode(1)
        a.nxt = a
        wr_a = weakref.ref(a)
        del a

        n1, n2 = SwarNode(10), SwarNode(20)
        n1.nxt, n2.nxt = n2, n1
        wr1, wr2 = weakref.ref(n1), weakref.ref(n2)
        del n1, n2

        m = SwarNode(30)
        box = [m, {"self": m}]
        m.nxt = box
        wr_m = weakref.ref(m)
        del m, box

        gc.collect()
        self.assertIsNone(wr_a())
        self.assertIsNone(wr1())
        self.assertIsNone(wr2())
        self.assertIsNone(wr_m())

        # 5b. Pure-scalar untracked birth MUST transition to GC-tracked on PyObject_IS_GC store!
        class PureVec3:
            def __init__(self, x: float, y: float, z: float):
                self.x = x
                self.y = y
                self.z = z

        self.assertTrue(_v16._swar_register_type(PureVec3, ("x", "y", "z"), True))
        v = PureVec3(1.0, 2.0, 3.0)
        v_info = _v16._swar_inspect_obj(v)
        self.assertTrue(v_info["inline_active"])
        if not _v16._abi_layout()["free_threaded"]:
            self.assertFalse(v_info["gc_tracked"])
        # Now store a cyclic GC container into pure-scalar object -> MUST become tracked & collectible!
        v.x = [v]
        self.assertTrue(_v16._swar_inspect_obj(v)["gc_tracked"])
        wr_v = weakref.ref(v)
        del v
        gc.collect()
        self.assertIsNone(wr_v())

        # 5c. Deep 1,500-node SWAR chain: iterative dealloc worklist must NOT overflow C stack!
        head = SwarNode(0)
        cur = head
        for idx in range(1, 1500):
            nxt = SwarNode(idx)
            cur.nxt = nxt
            cur = nxt
        tail_wr = weakref.ref(cur)
        del nxt
        del cur
        del head
        gc.collect()
        self.assertIsNone(tail_wr())

        # 5d. Exact sys.getrefcount invariance across SWAR stores, overwrites, and materialization
        sentinel = object()
        gc.collect()
        rc0 = sys.getrefcount(sentinel)
        holder = SwarNode(1, sentinel)
        self.assertEqual(sys.getrefcount(sentinel), rc0 + 1)
        holder.nxt = 42  # PyObj -> Int64 transition must decref old PyObj!
        self.assertEqual(sys.getrefcount(sentinel), rc0)
        holder.nxt = sentinel
        self.assertEqual(sys.getrefcount(sentinel), rc0 + 1)
        d = vars(holder)  # Materialization must transfer ref without leaking or underflowing!
        self.assertEqual(sys.getrefcount(sentinel), rc0 + 1)
        del d
        del holder
        gc.collect()
        self.assertEqual(sys.getrefcount(sentinel), rc0)

    # ------------------------------------------------------------------
    # 6. Shadowed Instance Methods, Dynamic @property, Custom __getattribute__
    # ------------------------------------------------------------------
    def test_shadowed_methods_property_and_custom_getattribute(self) -> None:
        class SwarCalc:
            def __init__(self, x: int, y: float):
                self.x = x
                self.y = y

            def compute(self, k: int) -> float:
                return float(self.x * k) + self.y

        self.assertTrue(_v16._swar_register_type(SwarCalc, ("x", "y"), False))

        class CustomGetAttr:
            def __init__(self, x: int):
                object.__setattr__(self, "x", x)

            def __getattribute__(self, name: str):
                if name == "x":
                    return object.__getattribute__(self, "x") + 100
                return object.__getattribute__(self, name)

            def compute(self, k: int) -> int:
                return self.x * k

        # Custom __getattribute__ MUST be declined by SWAR admission & IcRecipe!
        self.assertFalse(_v16._swar_register_type(CustomGetAttr, ("x",), False))
        cg_rec = _v16._probe_ic_recipe(CustomGetAttr, "x", "getattr")
        self.assertFalse(cg_rec["valid"])
        cg_mrec = _v16._probe_ic_recipe(CustomGetAttr, "compute", "method")
        self.assertFalse(cg_mrec["valid"])

        @v16.jit(warmup=1)
        def run_poly(objs, k: int):
            total = 0.0
            for o in objs:
                total = total + float(o.compute(k)) + float(o.x)
            return total

        c1 = SwarCalc(3, 0.5)
        c2 = SwarCalc(4, 1.5)
        cg = CustomGetAttr(5)
        objs = [c1, c2, cg]

        with v16.disabled():
            exp1 = run_poly(objs, 2)
        for _ in range(4):
            self.assertEqual(run_poly(objs, 2), exp1)

        # Now shadow `c2.compute` on the instance with a lambda -> PIC MUST detect shadowing!
        c2.compute = lambda k: 1000.0 + float(k)  # type: ignore[method-assign]
        with v16.disabled():
            exp2 = run_poly(objs, 2)
        self.assertEqual(run_poly(objs, 2), exp2)
        self.assertNotEqual(exp1, exp2)

        # Also test shadowing when method name IS a SWAR slot!
        class SwarSlotMethod:
            def __init__(self, x: int):
                self.x = x

            def m(self) -> int:
                return self.x + 1

        self.assertTrue(_v16._swar_register_type(SwarSlotMethod, ("x", "m"), False))
        sm = SwarSlotMethod(10)
        self.assertEqual(sm.m(), 11)
        mrec_before = _v16._probe_ic_recipe(SwarSlotMethod, "m", "method", sm)
        self.assertTrue(mrec_before["valid"])
        self.assertEqual(mrec_before["shadow_mode"], 3)  # SwarNegCache
        self.assertTrue(mrec_before["exec_unshadowed"])

        sm.m = lambda: 999  # type: ignore[method-assign]
        self.assertTrue(_v16._swar_inspect_obj(sm)["inline_active"])
        mrec_after = _v16._probe_ic_recipe(SwarSlotMethod, "m", "method", sm)
        self.assertFalse(mrec_after["exec_unshadowed"])
        self.assertEqual(sm.m(), 999)

        # Dynamic @property added to SWAR class after registration must win over SWAR slot!
        class SwarDynProp:
            def __init__(self, v: int):
                self.v = v

        self.assertTrue(_v16._swar_register_type(SwarDynProp, ("v",), False))
        dp = SwarDynProp(7)
        self.assertEqual(dp.v, 7)
        SwarDynProp.v = property(lambda self: 7777)  # type: ignore[assignment]
        self.assertEqual(dp.v, 7777)

    # ------------------------------------------------------------------
    # 7. Unified CacheIR-Lite IcRecipe Opcode & 8-Way Method PIC Oracle
    # ------------------------------------------------------------------
    def test_ic_recipe_ops_and_8way_poly_pic(self) -> None:
        class InlineObj:
            def __init__(self, x: int, y: float):
                self.x = x
                self.y = y

            def f(self, a: int) -> int:
                return self.x + a

        class SlotObj:
            __slots__ = ("x", "y")

            def __init__(self, x: int, y: float):
                self.x = x
                self.y = y

            def f(self, a: int) -> int:
                return self.x * 2 + a

        class SwarObj:
            def __init__(self, x: int, y: float):
                self.x = x
                self.y = y

            def f(self, a: int) -> int:
                return self.x * 3 + a

        self.assertTrue(_v16._swar_register_type(SwarObj, ("x", "y"), False))

        io = InlineObj(5, 1.5)
        so = SlotObj(6, 2.5)
        wo = SwarObj(7, 3.5)

        # Verify canonical linear IcRecipe ops for all 3 storage layouts
        r_in = _v16._probe_ic_recipe(InlineObj, "x", "getattr", io)
        self.assertTrue(r_in["valid"])
        self.assertEqual(r_in["ops"], [
            "GuardType", "GuardTypeVer", "GuardGenericGetAttr",
            "GuardNoManagedDict", "GuardInlineValid", "LoadInlineSlot",
        ])
        if not _v16._abi_layout()["free_threaded"]:
            self.assertTrue(r_in["exec_hit"])
            self.assertEqual(r_in["exec_value"], 5)

        r_sl = _v16._probe_ic_recipe(SlotObj, "x", "getattr", so)
        self.assertTrue(r_sl["valid"])
        self.assertEqual(r_sl["ops"], [
            "GuardType", "GuardTypeVer", "GuardGenericGetAttr", "LoadFixedSlot",
        ])
        self.assertTrue(r_sl["exec_hit"])
        self.assertEqual(r_sl["exec_value"], 6)

        r_sw = _v16._probe_ic_recipe(SwarObj, "x", "getattr", wo)
        self.assertTrue(r_sw["valid"])
        self.assertEqual(r_sw["ops"], [
            "GuardType", "GuardTypeVer", "GuardSwarShape", "LoadSwarSlot",
        ])
        self.assertTrue(r_sw["exec_hit"])
        self.assertEqual(r_sw["exec_value"], 7)

        # Verify setattr recipe execution on SWAR
        r_sw_st = _v16._probe_ic_recipe(SwarObj, "x", "setattr", wo, 123)
        self.assertTrue(r_sw_st["valid"])
        self.assertEqual(r_sw_st["ops"], [
            "GuardType", "GuardTypeVer", "GuardSwarShape", "StoreSwarSlot",
        ])
        self.assertEqual(r_sw_st["exec_rc"], 1)
        self.assertEqual(wo.x, 123)
        wo.x = 7

        # Verify 3-way LOAD_METHOD recipes (NoInstanceDict / InlineNegCache / SwarNegCache)
        rm_sl = _v16._probe_ic_recipe(SlotObj, "f", "method", so)
        self.assertTrue(rm_sl["valid"])
        self.assertEqual(rm_sl["shadow_mode"], 1)
        self.assertTrue(rm_sl["exec_unshadowed"])

        rm_in = _v16._probe_ic_recipe(InlineObj, "f", "method", io)
        self.assertTrue(rm_in["valid"])
        if not _v16._abi_layout()["free_threaded"]:
            self.assertEqual(rm_in["shadow_mode"], 2)
        self.assertTrue(rm_in["exec_unshadowed"])

        rm_sw = _v16._probe_ic_recipe(SwarObj, "f", "method", wo)
        self.assertTrue(rm_sw["valid"])
        self.assertEqual(rm_sw["shadow_mode"], 3)
        self.assertTrue(rm_sw["exec_unshadowed"])

        # End-to-end @v16.jit differential check across 8 polymorphic subclasses + SWAR updates
        subclasses = []
        for idx in range(8):
            def _make_step(mult):
                def step(self, v: int) -> int:
                    self.x = self.x + 1
                    return self.x * mult + v
                return step

            cls = type(f"PolySub{idx}", (), {"__init__": lambda self, x: setattr(self, "x", x), "step": _make_step(idx + 1)})
            if idx % 2 == 0:
                _v16._swar_register_type(cls, ("x",), False)
            subclasses.append(cls)

        @v16.jit(warmup=1)
        def run_8way(items, rounds: int) -> int:
            acc = 0
            n = len(items)
            for r in range(rounds):
                acc = acc + items[r % n].step(r)
            return acc

        ref_items = [c(i) for i, c in enumerate(subclasses)]
        jit_items = [c(i) for i, c in enumerate(subclasses)]
        with v16.disabled():
            exp = run_8way(ref_items, 64)
        for _ in range(3):
            ref_items = [c(i) for i, c in enumerate(subclasses)]
            jit_items = [c(i) for i, c in enumerate(subclasses)]
            with v16.disabled():
                exp = run_8way(ref_items, 64)
            got = run_8way(jit_items, 64)
            self.assertEqual(got, exp)
            self.assertEqual([o.x for o in jit_items], [o.x for o in ref_items])

    # ------------------------------------------------------------------
    # 8. Luau Per-Param trusted_hint_mask Isolation & ZJIT N=4 / PolySiteTable
    # ------------------------------------------------------------------
    def test_trusted_hint_mask_isolation_and_warmup_micro_profile(self) -> None:
        @v16.jit(warmup=1)
        def lying_param0(x: int, y: float, z: int):
            # Param 0 lies (receives str), while params 1 (float) and 2 (int) stay truthful!
            acc = y * 2.0 + float(z * 3)
            return (x, acc)

        # Warm up with truthful types so unit compiles with hints on params 0, 1, 2
        for _ in range(4):
            self.assertEqual(lying_param0(1, 2.5, 4), (1, 17.0))
        info0 = v16.inspect(lying_param0)
        self.assertTrue(info0["compiled"])
        self.assertTrue(info0["used_type_hints"])
        self.assertEqual(info0["trusted_hint_mask"] & 0b111, 0b111)

        # Trigger >3 TypeGuardMismatch bailouts specifically on param 0!
        for i in range(6):
            self.assertEqual(lying_param0(f"s{i}", 2.5, 4), (f"s{i}", 17.0))

        # Recompile happens on subsequent call; ONLY bit 0 must be cleared!
        self.assertEqual(lying_param0("after", 3.5, 5), ("after", 22.0))
        info1 = v16.inspect(lying_param0)
        mask = info1["trusted_hint_mask"]
        self.assertTrue(info1["compiled"])
        self.assertTrue(info1["used_type_hints"])
        self.assertEqual(info1["bailout_calls"], 0)
        self.assertEqual(mask & 0b001, 0, f"param 0 bit should be cleared, got {mask:#x}")
        self.assertEqual(mask & 0b110, 0b110, f"params 1 & 2 must stay trusted, got {mask:#x}")
        self.assertGreaterEqual(info1["poly_site_count"], 1)
        self.assertTrue((info1["param_poly_mask"] & 1) != 0)
        # Subsequent calls with mixed param 0 types must succeed with 0 bailouts!
        self.assertEqual(lying_param0(99, 1.5, 2), (99, 9.0))
        self.assertEqual(lying_param0("ok", 1.5, 2), ("ok", 9.0))
        self.assertEqual(v16.inspect(lying_param0)["bailout_calls"], 0)

        # ZJIT N=4 warmup micro-profile: observe polymorphic param 0 across first 4 calls!
        @v16.jit(warmup=5)
        def warmup_poly(a, b):
            return (a, b + 1)

        self.assertEqual(warmup_poly(1, 10), (1, 11))
        self.assertEqual(warmup_poly("two", 20), ("two", 21))
        self.assertEqual(warmup_poly(3.0, 30), (3.0, 31))
        self.assertEqual(warmup_poly([4], 40), ([4], 41))
        self.assertEqual(warmup_poly((5,), 50), ((5,), 51))
        self.assertEqual(warmup_poly(6, 60), (6, 61))
        winfo = v16.inspect(warmup_poly)
        self.assertGreaterEqual(winfo["warmup_profile_samples"], 4)
        self.assertTrue((winfo["param_poly_mask"] & 0b01) != 0)
        self.assertEqual(winfo["param_poly_mask"] & 0b10, 0)

    # ------------------------------------------------------------------
    # 9. Multi-Threaded Concurrent Read/Write & Materialization Stress
    # ------------------------------------------------------------------
    def test_multithreaded_swar_read_write_and_materialization_stress(self) -> None:
        class SharedSwar:
            def __init__(self, a: int, b: float, c):
                self.a = a
                self.b = b
                self.c = c

            def read_sum(self) -> float:
                return float(self.a) + self.b

        self.assertTrue(_v16._swar_register_type(SharedSwar, ("a", "b", "c"), False))

        @v16.jit(warmup=1)
        def touch_obj(o, idx: int) -> float:
            o.a = idx
            o.b = float(idx) * 0.5
            return o.read_sum()

        # Warm up JIT first
        warm = SharedSwar(1, 0.5, "w")
        for i in range(4):
            self.assertEqual(touch_obj(warm, i), float(i) * 1.5)

        n_threads = 8
        n_iters = 150
        shared_pool = [SharedSwar(i, float(i), f"init_{i}") for i in range(32)]
        errors: list[BaseException] = []
        barrier = threading.Barrier(n_threads)

        def worker(tid: int) -> None:
            try:
                barrier.wait()
                for step in range(n_iters):
                    obj = shared_pool[(tid * 7 + step) % len(shared_pool)]
                    # Mix JIT reads/writes, Python setattr/getattr, vars(), pickle, and dirty bypass!
                    _ = touch_obj(obj, step + tid)
                    obj.c = f"t{tid}_{step}"
                    _ = obj.a
                    _ = obj.b
                    if step % 17 == 0 and tid % 2 == 0:
                        d = vars(obj)
                        self.assertIn("a", d)
                    elif step % 19 == 0 and tid % 2 == 1:
                        object.__setattr__(obj, f"ext_{tid}", step)
                    elif step % 23 == 0:
                        _ = copy.copy(obj)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        self.assertEqual(errors, [], f"Concurrent SWAR stress failed: {errors!r}")
        # Every object in shared_pool must remain completely coherent and leak-free!
        for obj in shared_pool:
            self.assertIsInstance(obj.a, int)
            self.assertIsInstance(obj.b, float)
            self.assertIsInstance(obj.c, str)
        del obj
        wrs = [weakref.ref(o) for o in shared_pool]
        shared_pool.clear()
        gc.collect()
        for wr in wrs:
            self.assertIsNone(wr())

    # ------------------------------------------------------------------
    # 10. Pre-PR Adversarial Regressions (#1 DynDel, #2 DynGA/SA, #3 Type Unload, #5 ListF64)
    # ------------------------------------------------------------------
    def test_dynamic_del_dynamic_getattribute_setattr_type_unload_and_listf64_hint(self) -> None:
        # 10a. Dynamic C.__del__ attached AFTER SWAR registration must run on BOTH SWAR and pre-existing!
        class DynDel:
            def __init__(self, tag: str):
                self.tag = tag

        pre = DynDel("preexisting")
        self.assertTrue(_v16._swar_register_type(DynDel, ("tag",), False))
        sw = DynDel("swar")
        self.assertTrue(_v16._swar_inspect_obj(sw)["inline_active"])
        self.assertFalse(_v16._swar_inspect_obj(pre)["is_swar_instance"])

        del_hits: list[str] = []
        resurrected: list[object] = []

        def dyn_del(self):
            del_hits.append(self.tag)
            if self.tag == "resurrect" and not resurrected:
                resurrected.append(self)

        DynDel.__del__ = dyn_del  # type: ignore[attr-defined]
        res_obj = DynDel("resurrect")
        del pre, sw, res_obj
        gc.collect()
        self.assertIn("preexisting", del_hits)
        self.assertIn("swar", del_hits)
        self.assertIn("resurrect", del_hits)
        self.assertEqual(len(resurrected), 1)
        self.assertEqual(resurrected[0].tag, "resurrect")
        resurrected.clear()
        gc.collect()

        # 10b. Dynamic C.__getattribute__ and C.__setattr__ must invalidate IcRecipe & JIT PICs!
        class DynGA:
            def __init__(self, x: int):
                self.x = x

            def compute(self, k: int) -> int:
                return self.x + k

        self.assertTrue(_v16._swar_register_type(DynGA, ("x",), False))
        ga_obj = DynGA(10)

        @v16.jit(warmup=1)
        def loop_read(o, n: int) -> int:
            s = 0
            for i in range(n):
                s = s + o.x + i
            return s

        @v16.jit(warmup=1)
        def loop_call(o, n: int) -> int:
            s = 0
            for i in range(n):
                s = s + o.compute(i)
            return s

        # Warm JIT PIC on unoverridden SWAR class
        self.assertEqual(loop_read(ga_obj, 5), 60)
        self.assertEqual(loop_read(ga_obj, 5), 60)
        self.assertEqual(loop_call(ga_obj, 5), 60)
        self.assertEqual(loop_call(ga_obj, 5), 60)

        # Dynamically attach __getattribute__ -> IcRecipe MUST reject and PIC MUST delegate!
        def dyn_ga(self, name: str):
            if name == "x":
                return vars(self)["x"] + 100
            return object.__getattribute__(self, name)

        DynGA.__getattribute__ = dyn_ga  # type: ignore[method-assign]
        self.assertFalse(_v16._probe_ic_recipe(DynGA, "x", "getattr", ga_obj)["valid"])
        self.assertFalse(_v16._probe_ic_recipe(DynGA, "compute", "method", ga_obj)["valid"])
        self.assertEqual(loop_read(ga_obj, 5), 560)
        self.assertEqual(loop_call(ga_obj, 5), 560)

        # Dynamic C.__setattr__ must also invalidate IcRecipe & JIT setattr PICs!
        class DynSA:
            def __init__(self, x: int):
                self.x = x

        self.assertTrue(_v16._swar_register_type(DynSA, ("x",), False))
        sa_obj = DynSA(1)

        @v16.jit(warmup=1)
        def loop_write(o, v: int) -> int:
            for i in range(3):
                o.x = v + i
            return o.x

        self.assertEqual(loop_write(sa_obj, 10), 12)
        self.assertEqual(loop_write(sa_obj, 10), 12)

        sa_log: list[int] = []

        def dyn_sa(self, name: str, val):
            if name == "x":
                sa_log.append(val)
                vars(self)["x"] = val + 500
                return
            object.__setattr__(self, name, val)

        DynSA.__setattr__ = dyn_sa  # type: ignore[method-assign]
        self.assertFalse(_v16._probe_ic_recipe(DynSA, "x", "setattr", sa_obj, 5)["valid"])
        self.assertEqual(loop_write(sa_obj, 5), 507)
        self.assertEqual(sa_log, [5, 6, 7])
        self.assertEqual(sa_obj.x, 507)

        # 10b2. Dynamic C.__getattr__ AND del C.__getattr__ / del C.__getattribute__ / del C.__setattr__
        #       / del C.__delattr__ (plus pure-scalar untracked birth & object.__getattribute__!)
        #       must NEVER lose untouched existing SWAR instances' attributes!
        class DynAttrRestore:
            def __init__(self, x: int):
                self.x = x

        pre_r = DynAttrRestore(7)
        self.assertTrue(_v16._swar_register_type(DynAttrRestore, ("x",), False))
        untouched = DynAttrRestore(42)
        self.assertTrue(_v16._swar_inspect_obj(untouched)["inline_active"])

        # Add __getattr__: existing SWAR attr MUST still return 42; missing attr delegates!
        DynAttrRestore.__getattr__ = lambda self, name: f"FALLBACK:{name}"  # type: ignore[attr-defined]
        self.assertEqual(untouched.x, 42)
        self.assertEqual(untouched.missing_attr, "FALLBACK:missing_attr")
        self.assertEqual(pre_r.x, 7)
        self.assertEqual(pre_r.missing_attr, "FALLBACK:missing_attr")
        self.assertFalse(_v16._probe_ic_recipe(DynAttrRestore, "x", "getattr", untouched)["valid"])

        # Delete __getattr__: existing SWAR attr MUST still return 42 & missing raises AttributeError!
        del DynAttrRestore.__getattr__  # type: ignore[attr-defined]
        self.assertEqual(untouched.x, 42)
        with self.assertRaises(AttributeError):
            _ = untouched.missing_attr

        # Add then delete __getattribute__ (incl. object.__getattribute__ forwarding!) on untouched SWAR!
        class DynGARestore:
            def __init__(self, x: int):
                self.x = x

        self.assertTrue(_v16._swar_register_type(DynGARestore, ("x",), False))
        untouched2 = DynGARestore(30)
        self.assertTrue(_v16._swar_inspect_obj(untouched2)["inline_active"])
        DynGARestore.__getattribute__ = (  # type: ignore[method-assign]
            lambda self, name: object.__getattribute__(self, name) + 1000
            if name == "x"
            else object.__getattribute__(self, name)
        )
        self.assertEqual(untouched2.x, 1030)
        del DynGARestore.__getattribute__  # type: ignore[method-assign]
        self.assertEqual(untouched2.x, 30)

        # Add then delete __setattr__ & __delattr__ on untouched SWAR instance!
        class DynSARestore:
            def __init__(self, x: int):
                self.x = x

        self.assertTrue(_v16._swar_register_type(DynSARestore, ("x",), False))
        untouched3 = DynSARestore(55)
        sa_hits: list[int] = []
        DynSARestore.__setattr__ = lambda self, name, val: sa_hits.append(val)  # type: ignore[method-assign]
        untouched3.x = 123
        self.assertEqual(sa_hits, [123])
        self.assertEqual(untouched3.x, 55)
        del DynSARestore.__setattr__  # type: ignore[method-assign]
        untouched3.x = 88
        self.assertEqual(untouched3.x, 88)

        # Pure-scalar UNTRACKED SWAR instance demotion on dynamic __getattr__!
        class PureDemote:
            def __init__(self, v: float):
                self.v = v

        self.assertTrue(_v16._swar_register_type(PureDemote, ("v",), True))
        pv = PureDemote(3.5)
        self.assertTrue(_v16._swar_inspect_obj(pv)["inline_active"])
        PureDemote.__getattr__ = lambda self, name: f"PURE:{name}"  # type: ignore[attr-defined]
        self.assertEqual(pv.v, 3.5)
        self.assertEqual(pv.extra, "PURE:extra")
        self.assertTrue(_v16._swar_inspect_obj(pv)["gc_tracked"])
        del PureDemote.__getattr__  # type: ignore[attr-defined]
        self.assertEqual(pv.v, 3.5)

        # 10c. Dynamic SWAR class GC'd while a polymorphic JIT PIC survives (zero UAF!)
        @v16.jit(warmup=1)
        def poly_read(o) -> int:
            return o.x + 1

        for idx in range(16):
            ephem_cls = type(f"EphemSwar_{idx}", (), {"__init__": lambda self, v: setattr(self, "x", v)})
            self.assertTrue(_v16._swar_register_type(ephem_cls, ("x",), False))
            inst = ephem_cls(idx * 10)
            self.assertEqual(poly_read(inst), idx * 10 + 1)
            del inst, ephem_cls
            gc.collect()
        # Surviving PIC must still work cleanly on a fresh class!
        self.assertEqual(poly_read(_SwarPoint(41, 0.0, "ok")), 42)

        # 10d. ListF64 param_matches_hint must require strict float (preserving param 1's trusted bit!)
        @v16.jit(warmup=1)
        def list_f64_lie(xs: list[float], n: int) -> float:
            s = 0.0
            for i in range(n):
                s = s + xs[i]
            return s

        # Warm up with truthful list[float] and int
        for _ in range(4):
            self.assertEqual(list_f64_lie([1.5, 2.5, 3.5, 4.5], 4), 12.0)
        self.assertEqual(v16.inspect(list_f64_lie)["trusted_hint_mask"] & 0b11, 0b11)

        # Lie ONLY on param 0 by passing list[int] while param 1 stays truthful int!
        for _ in range(6):
            self.assertEqual(list_f64_lie([1, 2, 3, 4], 4), 10.0)
        self.assertEqual(list_f64_lie([1, 2, 3, 4], 4), 10.0)
        linfo = v16.inspect(list_f64_lie)
        lmask = linfo["trusted_hint_mask"]
        self.assertTrue(linfo["used_type_hints"])
        self.assertEqual(lmask & 0b01, 0, f"param 0 (list[float]) bit should clear, got {lmask:#x}")
        self.assertEqual(lmask & 0b10, 0b10, f"param 1 (int) bit must stay trusted, got {lmask:#x}")

    def test_post_se_ic_attr_inplace_and_math_sqrt_fallbacks(self) -> None:
        class _BodyInline:
            def __init__(self, d, r: float = 0.0, tag: object = "init"):
                self.d = d
                self.r = r
                self.tag = tag

        class _BodyAlt:
            def __init__(self, pad: int, d, r: float = 0.0, tag: object = "alt"):
                self.pad = pad
                self.d = d
                self.r = r
                self.tag = tag

        class _BodySlots:
            __slots__ = ("d", "r", "tag")

            def __init__(self, d, r: float = 0.0, tag: object = "slot"):
                self.d = d
                self.r = r
                self.tag = tag

        class _CustomFlt:
            def __init__(self, v: float):
                self.v = v

            def __float__(self) -> float:
                return self.v

        def step_bodies(bodies: list, bias: float, new_tag: object) -> float:
            acc = 0.0
            for i in range(len(bodies)):
                b = bodies[i]
                b.tag = new_tag
                b.r = math.sqrt(b.d) + bias
                acc = acc + b.r + math.fabs(b.d)
            return acc

        mono = [_BodyInline(4.0, 1.0), _BodyInline(9.0, 2.0), _BodyInline(16.0, 3.0)]
        for _ in range(10):
            step_bodies(mono, 0.5, "warm")
        jitted = v16.jit(warmup=1)(step_bodies)

        shared_f = float("3.125")
        mono[0].r = shared_f
        rc0 = sys.getrefcount(shared_f)
        self.assertEqual(jitted(mono, 0.25, "ok"), (2.25 + 4.0) + (3.25 + 9.0) + (4.25 + 16.0))
        self.assertEqual(shared_f, 3.125)
        self.assertEqual(sys.getrefcount(shared_f), rc0 - 1)

        def make_het():
            db = _BodyInline(25.0, 0.0)
            _ = vars(db)
            return [
                _BodyInline(-0.0, 1.0), _BodyAlt(99, 36.0, 2.0), _BodySlots(49.0, 3.0),
                db, _BodyInline(9, 4.0), _BodyInline(True, 5.0), _BodyInline(_CustomFlt(64.0), 6.0),
            ]

        het_jit, het_ref = make_het(), make_het()
        with v16.disabled():
            exp_het = step_bodies(het_ref, -0.0, "het")
        self.assertEqual(jitted(het_jit, -0.0, "het"), exp_het)
        self.assertEqual(_f64_bits(het_jit[0].r), _f64_bits(het_ref[0].r))
        self.assertEqual(_f64_bits(het_jit[0].r), _f64_bits(-0.0))
        self.assertEqual([b.r for b in het_jit[1:]], [b.r for b in het_ref[1:]])

        sp = [_BodyInline(float("inf"), 1.0), _BodyInline(float("nan"), 1.0)]
        self.assertTrue(math.isnan(jitted(sp, 0.0, "sp")) and math.isinf(sp[0].r))

        neg = [_BodyInline(4.0, 1.0), _BodyInline(-1.0, 9.0)]
        with self.assertRaises(ValueError):
            jitted(neg, 0.5, "neg")
        self.assertEqual((neg[0].r, neg[1].tag, neg[1].r), (2.5, "neg", 9.0))
        with self.assertRaises(ValueError):
            jitted([_BodyInline(_CustomFlt(-4.0), 1.0)], 0.0, "cneg")
        with self.assertRaises(TypeError):
            jitted([_BodyInline("bad", 1.0)], 0.0, "bad")

    def test_w74_inline_swar_5gate_and_2way_poly_method(self) -> None:
        class SwarState:
            def __init__(self, x: int = 0, y: float = 0.0) -> None:
                self.x = x
                self.y = y

        pre_stock = SwarState(5, 1.25)
        pre_stock.flag = False
        self.assertTrue(_v16._swar_register_type(SwarState, ("x", "y", "flag"), False))
        self.assertFalse(_v16._swar_inspect_obj(pre_stock)["is_swar_instance"])

        @v16.jit(warmup=1)
        def read_pair(w: SwarState) -> float:
            return float(w.x) + w.y

        @v16.jit(warmup=1)
        def hot_loop_rw(w: SwarState, n: int) -> float:
            acc = 0.0
            for i in range(n):
                w.x = i + 1
                w.y = float(i) * 0.5 + 0.25
                w.flag = (i & 1) == 0
                acc = acc + (1.0 if w.flag else 0.0)
            return acc + float(w.x) + w.y

        # 1. Hot JIT loop reading/writing float, int, and bool (w.flag MUST be exact True!)
        w = SwarState(3, 2.5)
        self.assertEqual(read_pair(w), 5.5)
        self.assertEqual(read_pair(w), 5.5)
        res = hot_loop_rw(w, 5)
        self.assertIs(w.flag, True)
        self.assertIs(type(w.flag), bool)
        self.assertEqual((w.x, w.y, res), (5, 2.25, 3.0 + 5.0 + 2.25))
        if not _v16._abi_layout()["free_threaded"]:
            self.assertTrue(_v16._swar_inspect_obj(w)["inline_active"])

        # 2. Out-of-loop object.__setattr__ dirty dict injection fallback
        w_dirty = SwarState(10, 4.0)
        object.__setattr__(w_dirty, "x", 500)
        object.__setattr__(w_dirty, "extra", "dirty_ok")
        self.assertEqual(read_pair(w_dirty), 504.0)
        self.assertEqual(hot_loop_rw(w_dirty, 3), 2.0 + 3.0 + 1.25)
        self.assertIs(w_dirty.flag, True)
        self.assertEqual(w_dirty.extra, "dirty_ok")

        # 3. Pre-registration stock instance passed into the SAME compiled JIT functions
        self.assertEqual(read_pair(pre_stock), 6.25)
        self.assertEqual(hot_loop_rw(pre_stock, 3), 2.0 + 3.0 + 1.25)
        self.assertIs(pre_stock.flag, True)

        # 4. Dynamic @property mounted on SwarState immediately invalidates inline tp_ver gate
        SwarState.x = property(  # type: ignore[assignment]
            lambda self: getattr(self, "_px", 1000),
            lambda self, v: object.__setattr__(self, "_px", v + 200),
        )
        w_prop = SwarState(1, 2.0)
        self.assertEqual(read_pair(w_prop), 203.0)
        self.assertEqual(hot_loop_rw(w_prop, 3), 2.0 + 203.0 + 1.25)
        self.assertEqual(w_prop.x, 203)

        # 5. 2-subclass polymorphic method call inline dispatch tree differential oracle
        class PolyBase:
            pass

        class PolySubInline(PolyBase):
            def __init__(self, x: int, y: float) -> None:
                self.x = x
                self.y = y

            def step(self, k: int) -> float:
                return float(self.x + k) + self.y

        class PolySubSlot(PolyBase):
            __slots__ = ("a", "b")

            def __init__(self, a: int, b: float) -> None:
                self.a = a
                self.b = b

            def step(self, k: int) -> float:
                return float(self.a * k) - self.b

        @v16.jit(warmup=2)
        def eval_one(o: PolyBase, k: int) -> float:
            return o.step(k)

        @v16.jit(warmup=1)
        def eval_batch(o: PolyBase, items: list, k: int) -> float:
            s = o.step(k)
            for it in items:
                s = s + it.step(k)
            return s

        a0, b0 = PolySubInline(4, 0.5), PolySubSlot(3, 1.25)
        mix = [a0, b0, PolySubInline(7, 2.0), PolySubSlot(5, 0.75)]
        for _ in range(3):
            self.assertEqual(eval_one(a0, 2), 6.5)
            self.assertEqual(eval_one(b0, 2), 4.75)
        with v16.disabled():
            exp_batch = eval_batch(a0, mix, 3)
        self.assertEqual(eval_batch(a0, mix, 3), exp_batch)
        self.assertEqual(eval_batch(b0, mix, 3), eval_one(b0, 3) + (exp_batch - eval_one(a0, 3)))
        intrs = [r["kind"] for r in v16.inspect(eval_one).get("lowered_intrinsics", [])]
        self.assertGreaterEqual(intrs.count("inline_py_func"), 2)
        batch_intrs = [r["kind"] for r in v16.inspect(eval_batch).get("lowered_intrinsics", [])]
        self.assertGreaterEqual(batch_intrs.count("inline_py_func"), 2)

        class SoloLeaf:
            def __init__(self, v: int) -> None:
                self.v = v

            def step(self, k: int) -> float:
                return float(self.v + k)

        @v16.jit(warmup=1)
        def no_cross_param_bleed(unused: PolyBase, box, k: int) -> float:
            return box.step(k)

        solo = SoloLeaf(10)
        for _ in range(3):
            self.assertEqual(no_cross_param_bleed(a0, solo, 5), 15.0)
        bleed_krns = [
            r["kernel"] for r in v16.inspect(no_cross_param_bleed).get("lowered_intrinsics", [])
        ]
        self.assertFalse(any("PolySub" in k for k in bleed_krns))

        # Shadowing an instance method on leaf must fall back to lambda cleanly!
        a0.step = lambda k: -99.5 + float(k)  # type: ignore[method-assign]
        with v16.disabled():
            exp_sh = eval_batch(a0, mix, 3)
        self.assertEqual(eval_batch(a0, mix, 3), exp_sh)

        class SwarMethLeaf:
            def __init__(self, x: int, y: float) -> None:
                self.x = x
                self.y = y

            def step(self, k: int) -> float:
                return float(self.x + k) + self.y

        self.assertTrue(_v16._swar_register_type(SwarMethLeaf, ("x", "y"), False))

        @v16.jit(warmup=1)
        def eval_swar_meth(o: SwarMethLeaf, k: int) -> float:
            return o.step(k)

        sm = SwarMethLeaf(4, 0.5)
        for _ in range(3):
            self.assertEqual(eval_swar_meth(sm, 2), 6.5)
        sm.step = lambda k: -42.0 + float(k)  # type: ignore[method-assign]
        self.assertEqual(eval_swar_meth(sm, 2), -40.0)

        # 6. Slotted class (__slots__ without __dict__) runtime method monkey-patch invalidation
        class SlotMethLeaf:
            __slots__ = ("a", "b")

            def __init__(self, a: int, b: float) -> None:
                self.a = a
                self.b = b

            def step(self, k: int) -> float:
                return float(self.a + k) + self.b

        @v16.jit(warmup=1)
        def eval_slot_meth(o: SlotMethLeaf, k: int) -> float:
            return o.step(k)

        sl = SlotMethLeaf(4, 0.5)
        for _ in range(3):
            self.assertEqual(eval_slot_meth(sl, 2), 6.5)
        sl_intrs = [r["kind"] for r in v16.inspect(eval_slot_meth).get("lowered_intrinsics", [])]
        self.assertIn("inline_py_func", sl_intrs)
        SlotMethLeaf.step = lambda self, k: float(self.a * 100 + k)  # type: ignore[method-assign]
        self.assertEqual(eval_slot_meth(sl, 2), 402.0)

        def step_v3(self: SlotMethLeaf, k: int) -> float:
            return float(self.a - k) - self.b

        SlotMethLeaf.step = step_v3  # type: ignore[assignment]
        for _ in range(3):
            self.assertEqual(eval_slot_meth(sl, 2), 1.5)

        # 7. Hot-loop SWAR bool toggling stays inline (immortal rc32 < 0) & mortal PyObj decrefs
        class SwarBoolToggle:
            def __init__(self, flag: object = False) -> None:
                self.flag = flag

        self.assertTrue(_v16._swar_register_type(SwarBoolToggle, ("flag",), False))

        @v16.jit(warmup=1)
        def toggle_bool_hot(w: SwarBoolToggle, n: int) -> int:
            acc = 0
            for i in range(n):
                w.flag = (i & 1) == 0
                if w.flag:
                    acc = acc + 1
            return acc

        wb = SwarBoolToggle(False)
        self.assertEqual(toggle_bool_hot(wb, 4), 2)
        self.assertEqual(toggle_bool_hot(wb, 64), 32)
        self.assertIs(wb.flag, False)
        self.assertEqual(toggle_bool_hot(wb, 65), 33)
        self.assertIs(wb.flag, True)
        if not _v16._abi_layout()["free_threaded"]:
            wb_info = _v16._swar_inspect_obj(wb)
            self.assertTrue(wb_info["inline_active"])
            self.assertEqual(wb_info["slot_tags"] & 0b11, 0b11)
            dry = _v16.compile_dry_run(toggle_bool_hot, [wb, 4])
            asm_ops = " ".join(r["asm"] for r in dry.get("ir_asm_map", []))
            self.assertTrue("ldrsw" in asm_ops or "movsxd" in asm_ops or "movslq" in asm_ops)

        dropped: list[int] = []

        class MortalSentinel:
            def __del__(self) -> None:
                dropped.append(1)

        wb.flag = MortalSentinel()
        self.assertEqual(dropped, [])
        self.assertEqual(toggle_bool_hot(wb, 5), 3)
        self.assertEqual(dropped, [1])
        self.assertIs(wb.flag, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
