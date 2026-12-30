# SPDX-License-Identifier: MIT
import gc


def triple(x):
    return x + 1, x * 2, x - 3


def tuple_calls(seed):
    acc = 0
    for i in range(256):
        a, b, c = triple(seed + i)
        acc += a + b + c
    return acc


def wide(a, b, c, d, e, f, g, h, i, j, k, l):
    return a + b + c + d + e + f + g + h + i + j + k + l


def even(n):
    return 1 if n == 0 else odd(n - 1)


def odd(n):
    return 0 if n == 0 else even(n - 1)


class Base:
    def compute(receiver, value):
        return value * 3 + 1

    @staticmethod
    def static(value):
        return value + 2

    @classmethod
    def class_call(cls, value):
        return cls().compute(value)

    def __call__(receiver, value):
        return receiver.compute(value)


class A(Base):
    pass


class B(Base):
    pass


class C(Base):
    pass


class D(Base):
    pass


class E(Base):
    def compute(receiver, value):
        return value * 4 + 1


class F(Base):
    def compute(receiver, value):
        return value * 5 + 1


class G(Base):
    def compute(receiver, value):
        return value * 6 + 1


class H(Base):
    def compute(receiver, value):
        return value * 7 + 1


def dispatch(seed, objects):
    acc = 0
    for i in range(256):
        acc += objects[i % len(objects)].compute(seed + i)
    return acc


def closure(value):
    def fn(x):
        return x + value
    return fn


def shapes(seed):
    fn = closure(seed)
    acc = 0
    for i in range(128):
        acc += Base.static(i) + Base.class_call(i) + fn(i)
    fn.__closure__[0].cell_contents = seed + 1
    return acc, fn(2)


def signatures(seed):
    acc = 0.0
    for value in (seed, float(seed), True, seed + (1 << 64)):
        acc += wide(value, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
    return acc


def arity17(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16):
    return (a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13 + a14 + a15) ^ a16


def run_arity17(seed):
    acc = 0
    for i in range(128):
        v = seed + i
        acc += arity17(v, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, i)
    return acc


def wrap_scale(factor, bias):
    def deco(fn):
        def inner(x):
            return fn(x) * factor + bias
        return inner
    return deco


@wrap_scale(2, 1)
@wrap_scale(3, 5)
@wrap_scale(5, 7)
def decorated_leaf(x):
    return x + 11


def run_decorated(seed):
    acc = 0
    for i in range(256):
        acc += decorated_leaf(seed + i)
    return acc


def run_dunder_call(seed):
    objs = (A(), E(), F(), G())
    acc = 0
    for i in range(256):
        acc += objs[i & 3](seed + i)
    return acc


def d0(x):
    return x * 3 + 1
def d1(x):
    return d0(x + 1) + 2
def d2(x):
    return d1(x + 2) + 3
def d3(x):
    return d2(x + 3) + 4
def d4(x):
    return d3(x + 4) + 5
def d5(x):
    return d4(x + 5) + 6


def run_inline_depth(seed):
    acc = 0
    for i in range(256):
        acc += d5(seed + i)
    return acc


def kw_target(a, b=1, *, c=2, d=3):
    return a * b + c - d


def run_kwargs_bridge(seed):
    acc = 0
    for i in range(256):
        extra = {'c': i + 1, 'd': (seed + i) & 15}
        acc += kw_target(seed + i, b=3, **extra)
    return acc


def run_c_profile_c_call(seed):
    events = 0
    def prof(frame, event, arg):
        nonlocal events
        if event == 'c_call':
            events += 1
    import sys
    sys.setprofile(prof)
    try:
        acc = 0
        for i in range(128):
            acc += abs(-(seed + i)) + min(seed + i, i * 3)
    finally:
        sys.setprofile(None)
    return acc, events


def prepare(case, seed):
    name = case.workload
    table = {
        'sig_table_tuple_ret': tuple_calls,
        'sig_table_12arg_slot4_generic': signatures,
        'staticmethod_classmethod_closure': shapes,
        'arity_17_fallback': run_arity17,
        'decorator_chain_3deep': run_decorated,
        'callable_dunder_call': run_dunder_call,
        'inline_depth_cap': run_inline_depth,
        'kwargs_bridge_call': run_kwargs_bridge,
        'c_profile_c_call_fallback': run_c_profile_c_call,
    }
    if name in table:
        fn = table[name]
        return lambda seq: fn(seed + seq)
    if name == 'sig_table_mutual_recursion':
        return lambda seq: (even(20 + (seed + seq) % 17), seed + seq)
    objects = [cls() for cls in (A, B, C, D, E, F, G, H)]
    if name == 'inherited_method_dedup':
        objects = objects[:4]
    elif name != 'pic_non_self_2_4_8way':
        raise KeyError(name)
    return lambda seq: dispatch(seed + seq, objects)


def hot_targets(case, target):
    """Return explicit hot Python functions executed by callable_dispatch cases."""
    table = {
        'sig_table_tuple_ret': (tuple_calls, triple),
        'sig_table_12arg_slot4_generic': (signatures, wide),
        'sig_table_mutual_recursion': (even, odd),
        'staticmethod_classmethod_closure': (shapes, Base.static, Base.class_call),
        'arity_17_fallback': (run_arity17, arity17),
        'decorator_chain_3deep': (run_decorated, decorated_leaf),
        'callable_dunder_call': (run_dunder_call, Base.__call__, Base.compute, E.compute, F.compute, G.compute),
        'inline_depth_cap': (run_inline_depth, d5, d4, d3, d2, d1, d0),
        'kwargs_bridge_call': (run_kwargs_bridge, kw_target),
        'c_profile_c_call_fallback': (run_c_profile_c_call,),
        'inherited_method_dedup': (dispatch, Base.compute),
        'pic_non_self_2_4_8way': (dispatch, Base.compute, E.compute, F.compute, G.compute, H.compute),
    }
    return table[case.workload]


def verify(case, before, after, capabilities):
    if case.number == 14:
        assert after['virt_commits_emitted'] == 0
        assert after['cutpoint_hits'] == before['cutpoint_hits']
        assert after['resume_steps'] == before['resume_steps']
