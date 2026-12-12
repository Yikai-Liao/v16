# SPDX-License-Identifier: MIT
"""Observations at a call which writes before its result is known."""


def produce(log, x):
    log.append(x)
    return x + 1


def assign(log, x, previous):
    try:
        previous = produce(log, x)
    except TypeError:
        pass
    return previous


def unpack(log, x):
    first, second = produce(log, x)
    return first, second


def around_call(log, x):
    captured = binding
    result = produce(log, x)
    return captured, result, binding


class Rebind:
    def __add__(self, other):
        global binding
        binding = self
        return other


class Reply:
    def __init__(self, result):
        self.result = result

    def __add__(self, other):
        assert other == 1
        return self.result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")

    marker = object()
    for x in (4, 2**63 - 1):
        writes = []
        answer = assign(writes, x, marker)
        assert type(answer) is int and answer == x + 1
        assert writes == [x]

    writes = []
    assert assign(writes, None, marker) is marker
    assert writes == [None]

    writes = []
    reply = Reply((marker, marker))
    assert assign(writes, reply, None) is reply.result
    assert writes == [reply]
    writes = []
    first, second = unpack(writes, reply)
    assert first is second is marker and writes == [reply]

    writes = []
    binding = marker
    change = Rebind()
    before, result, after = around_call(writes, change)
    assert before is marker and result == 1 and after is change
    assert writes == [change]

    writes = []
    short = Reply((marker,))
    try:
        unpack(writes, short)
    except ValueError as error:
        site = error.__traceback__.tb_next
        assert site.tb_frame.f_code is unpack.__code__ and site.tb_next is None
        assert writes == [short]
    else:
        raise AssertionError("expected the caller's unpack to fail")
