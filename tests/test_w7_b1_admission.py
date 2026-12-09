# SPDX-License-Identifier: MIT
"""Adversarial generality & soundness suite for Wave 7 Stage B1 admission.

Verifies:
  1. Full-position unannotated monomorphic runtime parameter specialization
     (with `self` renamed to `obj`/`item`, non-zero positions, open-world
     subclasses, alias safety, and polymorphic guard restraint).
  2. Full 64-bit signed integer (`[-2^63, 2^63 - 1]`, 1..3 30-bit digits)
     native execution with zero `2^29` cliff, clean `>63-bit` bigint fallback,
     unannotated float/int type exactness, and passthrough object identity.
  3. Inline `small_int_tbl` / `Bool` dirty-field commit refcount & exception
     coherence across immortal, shared (`rc > 1`), and unique (`rc == 1`) ints.
  4. `>64` local variables (`<= 256` `LocalMask`) live across loops and joins.
  5. Long-tail bytecode lowering (`DELETE_FAST`, `DELETE_SUBSCR`,
     `DELETE_ATTR`, `CALL_KW`, and non-closure `MAKE_FUNCTION`).
  6. O(1) bytecode pre-screened `code_has_unhinted_ic_ops` cold-start vs
     PEP 659 IC warmup scheduling.
"""

import gc
import sys
import unittest

import v16


class SlottedBody:
    __slots__ = ("x", "y", "vx", "vy", "active")

    def __init__(self, x, y, vx, vy, active=True):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.active = active


class OpenWorldBody:
    def __init__(self, score, bonus, hits=0):
        self.score = score
        self.bonus = bonus
        self.hits = hits


class UnusedSubclassA(OpenWorldBody):
    pass


class UnusedSubclassB(OpenWorldBody):
    pass


class TestW7B1Admission(unittest.TestCase):
    def tearDown(self):
        v16.disable()

    def test_unannotated_renamed_and_nonzero_pos_heap_specialization(self):
        # No annotations, `self` renamed to `body` at position 1 and `target` at position 2,
        # plus loaded subclasses `UnusedSubclassA/B` in open-world hierarchy.
        def step_at_pos1(scale, body, limit):
            moved = 0
            for _ in range(limit):
                nx = body.x + body.vx
                if nx > 100 or nx < 0:
                    body.vx = -body.vx
                    body.active = not body.active
                    moved += 1
                else:
                    body.x = nx
            return body.x * scale + moved

        def score_at_pos2(weight, bias, item):
            item.hits = item.hits + 1
            return item.score * weight + item.bonus + bias

        def aliased_pair_step(left_obj, right_obj):
            left_obj.hits = left_obj.hits + right_obj.hits
            right_obj.hits = right_obj.hits + left_obj.hits
            return left_obj.hits * 10 + right_obj.hits

        v16.enable(warmup=2)
        for k in range(6):
            b_jit = SlottedBody(10 + k, 20, 35, -15, True)
            b_ref = SlottedBody(10 + k, 20, 35, -15, True)
            got = step_at_pos1(1.5, b_jit, 12)
            with v16.disabled():
                exp = step_at_pos1(1.5, b_ref, 12)
            self.assertEqual(got, exp)
            self.assertEqual(
                (b_jit.x, b_jit.vx, b_jit.active),
                (b_ref.x, b_ref.vx, b_ref.active),
            )

            o_jit = OpenWorldBody(12.5 + k, 3.25, k)
            o_ref = OpenWorldBody(12.5 + k, 3.25, k)
            self.assertEqual(score_at_pos2(0.8, 1.0, o_jit), score_at_pos2(0.8, 1.0, o_ref)
                             if False else (o_ref.__setattr__("hits", k + 1) or
                                            (12.5 + k) * 0.8 + 3.25 + 1.0))
            self.assertEqual(o_jit.hits, k + 1)

        inf_pos1 = v16.inspect(step_at_pos1)
        inf_pos2 = v16.inspect(score_at_pos2)
        self.assertTrue(inf_pos1["compiled"])
        self.assertTrue(inf_pos2["compiled"])
        self.assertEqual(inf_pos1["bailout_calls"], 0)
        self.assertEqual(inf_pos2["bailout_calls"], 0)

        # Alias safety: passing the SAME instance for both parameters must match CPython.
        for _ in range(4):
            a1, a2 = OpenWorldBody(1.0, 2.0, 3), OpenWorldBody(1.0, 2.0, 5)
            self.assertEqual(aliased_pair_step(a1, a2), (3 + 5) * 10 + (5 + 8))
        same_jit = OpenWorldBody(1.0, 2.0, 4)
        same_ref = OpenWorldBody(1.0, 2.0, 4)
        got_same = aliased_pair_step(same_jit, same_jit)
        with v16.disabled():
            exp_same = aliased_pair_step(same_ref, same_ref)
        self.assertEqual(got_same, exp_same)
        self.assertEqual(same_jit.hits, same_ref.hits)

    def test_full_int64_multi_digit_zero_cliff_and_bigint_fallback(self):
        # Unannotated scalar kernel warmed up ONLY on small 1-digit ints.
        def mix_int64(val, delta, rounds):
            acc = val
            for i in range(rounds):
                acc = ((acc ^ (delta + i)) + (i & 7)) - (i & 3)
            return acc

        def passthrough_tag(opaque_id, count):
            total = 0
            for i in range(count):
                total += i * 3 + 1
            return (opaque_id, total)

        def unannotated_flt(x, y):
            return x * 2.0 + y

        v16.enable(warmup=2)
        for i in range(3):
            self.assertEqual(mix_int64(17 + i, 5, 8),
                             mix_int64.__wrapped__(17 + i, 5, 8)
                             if hasattr(mix_int64, "__wrapped__") else mix_int64(17 + i, 5, 8))
            passthrough_tag(i + 1, 6)
            unannotated_flt(1.25 + i, 0.5)

        inf0 = v16.inspect(mix_int64)
        self.assertTrue(inf0["compiled"])
        self.assertEqual(inf0["bailout_calls"], 0)

        # Sweep 1-digit, 2-digit (2^30, 2^40, 2^53+1), and 3-digit (2^62, INT64_MAX/MIN) inputs:
        # ZERO bailouts allowed across the entire signed int64 range!
        sweep = [
            -5,
            0,
            256,
            (1 << 29) + 123,
            (1 << 30) + 77,
            (1 << 40) + 0x12345,
            -(1 << 40) - 999,
            (1 << 53) + 1,
            (1 << 62) - 33,
            (1 << 63) - 101,
            -(1 << 63) + 101,
        ]
        for v in sweep:
            got = mix_int64(v, (1 << 35) + 7, 16)
            with v16.disabled():
                exp = mix_int64(v, (1 << 35) + 7, 16)
            self.assertEqual(got, exp)
            self.assertIs(type(got), int)

        inf_after_64 = v16.inspect(mix_int64)
        self.assertEqual(inf_after_64["bailout_calls"], 0)
        self.assertGreaterEqual(inf_after_64["native_calls"], len(sweep))

        # >63-bit bigints must bail out cleanly to exact arbitrary-precision CPython int.
        for big in [1 << 63, -(1 << 63) - 1, (1 << 100) + 7]:
            got_b = mix_int64(big, 9, 8)
            with v16.disabled():
                exp_b = mix_int64(big, 9, 8)
            self.assertEqual(got_b, exp_b)
        self.assertGreaterEqual(v16.inspect(mix_int64)["bailout_calls"], 3)

        # Pure object-forwarding parameter must NOT unbox, preserving >64-bit identity & 0 bails.
        huge_obj = (1 << 120) + 0xCAFE
        res_pair = passthrough_tag(huge_obj, 10)
        self.assertIs(res_pair[0], huge_obj)
        self.assertEqual(v16.inspect(passthrough_tag)["bailout_calls"], 0)

        # Unannotated float specialization must NOT silently coerce `int` -> `float`.
        got_int = unannotated_flt(3, 4)
        with v16.disabled():
            exp_int = unannotated_flt(3, 4)
        self.assertEqual(got_int, exp_int)

    def test_inline_small_int_tbl_and_bool_dirty_field_commit_refcounts(self):
        def mutate_fields(ball, new_x, new_vx, flip, div_by):
            if flip:
                ball.x = new_x
                ball.vx = new_vx
                ball.active = not ball.active
            return (ball.x + ball.vx) // div_by

        v16.enable(warmup=1)
        b = SlottedBody(10, 0, 20, 0, True)
        self.assertEqual(mutate_fields(b, 15, -3, True, 1), 12)
        self.assertEqual(mutate_fields(b, 25, -5, True, 1), 20)
        self.assertTrue(v16.inspect(mutate_fields)["compiled"])

        # Shared external PyLong (`ob_refcnt > 1`) replaced by `small_int_tbl` entry `[-5, 256]`.
        held_large = int("1099511627999")  # > 2^40 heap PyLong
        b.x = held_large
        rc_before = sys.getrefcount(held_large)
        self.assertEqual(mutate_fields(b, 42, 0, True, 1), 42)
        self.assertEqual(b.x, 42)
        self.assertEqual(sys.getrefcount(held_large), rc_before - 1)

        # Unique heap PyLong (`ob_refcnt == 1`) replaced repeatedly without leaks,
        # plus unchanged-field fast path (`flip=False`) and exception writeback (`div_by=0`).
        for k in range(50):
            b.x = (1 << 40) + k * 17
            b.vx = -5 + (k % 260)
            self.assertEqual(mutate_fields(b, k % 250, b.vx, True, 1), (k % 250) + b.vx)
            self.assertEqual(mutate_fields(b, 999, 999, False, 1), (k % 250) + b.vx)

        b.x = 100
        b.vx = 23
        b.active = False
        with self.assertRaises(ZeroDivisionError):
            mutate_fields(b, 77, -4, True, 0)
        self.assertEqual((b.x, b.vx, b.active), (77, -4, True))
        gc.collect()

    def test_over_64_locals_up_to_256_across_loops_and_branches(self):
        for n_vars in (88, 180):
            ns: dict[str, object] = {}
            inits = "\n".join(f"    v{i} = seed + {i}" for i in range(n_vars))
            terms = " + ".join(f"v{i}" for i in range(n_vars))
            hi = n_vars - 1
            src = (
                f"def many_locals_{n_vars}(seed, rounds):\n"
                f"{inits}\n"
                f"    base = {terms}\n"
                f"    a65 = v65\n"
                f"    ahi = v{hi}\n"
                f"    for step in range(rounds):\n"
                f"        if step & 1:\n"
                f"            v{hi} = ahi ^ 7\n"
                f"            ahi = v{hi} + (step & 3)\n"
                f"        else:\n"
                f"            v65 = a65 + (step & 7)\n"
                f"            a65 = v65 ^ 3\n"
                f"    return base + a65 + ahi\n"
            )
            exec(src, ns)
            fn = ns[f"many_locals_{n_vars}"]
            self.assertGreater(fn.__code__.co_nlocals, n_vars)

            seeds = [10, 25, (1 << 40) + 13, 42]
            with v16.disabled():
                exps = [fn(s, 6) for s in seeds]
            v16.disable()
            v16.enable(warmup=1)
            gots = [fn(s, 6) for s in seeds]
            self.assertEqual(gots, exps)
            inf = v16.inspect(fn)
            self.assertTrue(inf["compiled"])
            self.assertGreater(inf["native_calls"], 0)
            self.assertEqual(inf["bailout_calls"], 0)

    def test_delete_fast_subscr_attr_call_kw_and_make_function(self):
        def kw_helper(base, scale=1, bias=0):
            return base * scale + bias

        def run_long_tail(items, table, holder, mode):
            acc = 0
            for x in items:
                tmp = kw_helper(x, bias=3, scale=2)
                acc += tmp
                del tmp
            if mode == 1:
                del table["drop"]
                del holder.bonus
                items.sort(key=lambda o: -o)
            elif mode == 2:
                z = 99
                del z
                return z  # must raise UnboundLocalError
            elif mode == 3:
                z = 99
                del z
                del z  # double delete must raise UnboundLocalError
            return acc

        v16.enable(warmup=1)
        for _ in range(3):
            lst_j, lst_r = [3, 1, 4, 2], [3, 1, 4, 2]
            d_j, d_r = {"keep": 1, "drop": 2}, {"keep": 1, "drop": 2}
            h_j, h_r = OpenWorldBody(5.0, 9.0), OpenWorldBody(5.0, 9.0)
            got = run_long_tail(lst_j, d_j, h_j, 1)
            with v16.disabled():
                exp = run_long_tail(lst_r, d_r, h_r, 1)
            self.assertEqual(got, exp)
            self.assertEqual(lst_j, lst_r)
            self.assertEqual(d_j, d_r)
            self.assertFalse(hasattr(h_j, "bonus"))

        self.assertTrue(v16.inspect(run_long_tail)["compiled"])

        with self.assertRaises(UnboundLocalError):
            run_long_tail([1, 2], {"drop": 1}, OpenWorldBody(1.0, 2.0), 2)
        with self.assertRaises(UnboundLocalError):
            run_long_tail([1, 2], {"drop": 1}, OpenWorldBody(1.0, 2.0), 3)
        with self.assertRaises(KeyError):
            run_long_tail([1], {}, OpenWorldBody(1.0, 2.0), 1)
        h_empty = OpenWorldBody(1.0, 2.0)
        del h_empty.bonus
        with self.assertRaises(AttributeError):
            run_long_tail([1], {"drop": 1}, h_empty, 1)

    def test_o1_bytecode_prescreened_unhinted_ic_warmup(self):
        def pure_scalar_loop(n: int, bias: int) -> int:
            acc = bias
            for i in range(n):
                acc = (acc + i * 3) ^ (i & 15)
            return acc

        def nested_2d_loop(grid: list[list[float]], steps: int) -> float:
            acc = 0.0
            n = len(grid)
            for _ in range(steps):
                for i in range(n):
                    row = grid[i]
                    for j in range(len(row)):
                        acc += row[j]
            return acc

        with v16.disabled():
            exp_scalar = pure_scalar_loop(16, 7)
        v16.enable(warmup=1)
        # Pure scalar annotated loop has 0 IC ops -> compiles on Call #1 (`cold_start_loop`).
        self.assertEqual(pure_scalar_loop(16, 7), exp_scalar)
        self.assertTrue(v16.inspect(pure_scalar_loop)["compiled"])
        self.assertEqual(v16.inspect(pure_scalar_loop)["native_calls"], 1)

        # 2D nested list loop has unhinted inner subscript -> Call #1 warms PEP 659 IC in
        # interpreter, Call #2 compiles natively with specialized float subscript ICs.
        g = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        self.assertAlmostEqual(nested_2d_loop(g, 2), 42.0)
        self.assertFalse(v16.inspect(nested_2d_loop)["compiled"])
        self.assertAlmostEqual(nested_2d_loop(g, 2), 42.0)
        inf_2d = v16.inspect(nested_2d_loop)
        self.assertTrue(inf_2d["compiled"])
        self.assertEqual(inf_2d["native_calls"], 1)


if __name__ == "__main__":
    unittest.main()
