# SPDX-License-Identifier: MIT
"""Exercise the proposed async boundary with an ordinary CPython extension."""

import asyncio
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
import inspect
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import types


def build_extension(directory: str, name: str) -> types.ModuleType:
    source = Path(__file__).with_name(name + ".c")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    output = Path(directory) / (name + suffix)
    link = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
    subprocess.run(
        [
            "cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-fPIC", *link,
            "-I", sysconfig.get_path("include"), str(source), "-o", str(output),
        ],
        check=True,
    )
    spec = spec_from_file_location(name, output)
    if spec is None or spec.loader is None:
        raise ImportError(output)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_runtime():
    if not __debug__ or sys.implementation.name != "cpython" or sys.version_info < (3, 12):
        raise RuntimeError("use CPython 3.12+ with assertions enabled")
    gil = sys._is_gil_enabled() if sys.version_info >= (3, 13) else True
    if sysconfig.get_config_var("Py_GIL_DISABLED") and gil:
        raise RuntimeError("the free-threaded run requires the GIL disabled")
    print(sys.version, "gil", gil)


@dataclass(frozen=True)
class Trace:
    events: tuple[str | bytes, ...]
    outcome: str


def verify_observation(native):
    async def child(x):
        return x + 1

    async def caller(x, omit):
        if omit:
            return x + 1
        return await child(x)

    # Each outer coroutine exists before C installs the observer. Neither yields.
    original = native.observe_immediate(caller(41, omit=False))
    mutant = native.observe_immediate(caller(41, omit=True))
    assert original == (42, True) and mutant == (42, False), (original, mutant)
    print("immediate (value, child observed)", original, mutant)


async def exchange(native, scenario: str, specialize: bool) -> tuple[Trace, int]:
    loop = asyncio.get_running_loop()
    started = loop.create_future()
    writable = loop.create_future()
    events = []
    hits = 0
    original = sum

    class Payload(bytes):
        def __iter__(self):
            events.append("iterate")
            return iter((17,))

    def replacement(data):
        events.append("replacement")
        return len(data)

    def apply(fn, data):
        nonlocal hits
        if specialize and fn is original:
            result = native.try_sum(data)
            if result is not NotImplemented:
                hits += 1
                return result
        return fn(data)

    async def receive():
        loop.call_soon(events.append, "turn")
        await asyncio.sleep(0)
        data = Payload(b"ab") if scenario == "subclass" else b"ab"
        return {"type": "http.request", "body": data}

    async def send(message):
        if message["type"] == "http.response.start":
            events.append("start")
            started.set_result(native.owner(None))
            await writable
        else:
            assert message["type"] == "http.response.body"
            events.append(message["body"])

    async def app(scope, receive, send):
        assert native.owner(None) is coro
        try:
            data = (await receive())["body"]
            selected = scope["fn"]
            await send({"type": "http.response.start", "status": 200})
            assert native.owner(None) is coro
            old = apply(selected, data)
            new = apply(scope["fn"], data)
            await send({"type": "http.response.body", "body": bytes((old, new))})
        finally:
            events.append("cleanup")
            await asyncio.sleep(0)
            events.append("closed")

    scope = {"type": "http", "fn": original}
    coro = app(scope, receive, send)
    assert inspect.iscoroutine(coro) and type(coro) is types.CoroutineType
    frame = coro.cr_frame
    assert coro.cr_code is app.__code__ and native.owner(frame) is coro
    task = asyncio.create_task(coro)
    await asyncio.wait((task, started), return_when=asyncio.FIRST_COMPLETED)
    if task.done():
        await task
        raise AssertionError("send did not suspend")
    sender = started.result()
    assert task.get_coro() is coro and coro.cr_frame is frame
    assert coro.cr_suspended and coro.cr_await is sender
    assert native.owner(frame) is coro and native.owner(sender.cr_frame) is sender
    if scenario == "rebind":
        scope["fn"] = replacement
    elif scenario == "locals":
        frame.f_locals["selected"] = replacement

    if scenario == "cancel":
        task.cancel()
    elif scenario == "disconnect":
        writable.set_exception(BrokenPipeError())
    else:
        writable.set_result(None)

    outcome = "returned"
    try:
        await task
    except (asyncio.CancelledError, BrokenPipeError) as error:
        outcome = type(error).__name__
    assert coro.cr_frame is None and coro.cr_await is None
    assert task.cancelled() == (scenario == "cancel"), (scenario, outcome, events)
    return Trace(tuple(events), outcome), hits


async def verify(native):
    unchanged = ((bytes((195, 195)),), "returned", 2)
    edited = (("replacement", bytes((2, 195))), "returned", 1)
    cases = {
        "resume": unchanged,
        "rebind": (("replacement", bytes((195, 2))), "returned", 1),
        "locals": edited if sys.version_info >= (3, 13) else unchanged,
        "subclass": (("iterate", "iterate", bytes((17, 17))), "returned", 0),
        "cancel": ((), "CancelledError", 0),
        "disconnect": ((), "BrokenPipeError", 0),
    }
    for scenario, (middle, outcome, hits) in cases.items():
        expected = Trace(("turn", "start", *middle, "cleanup", "closed"), outcome)
        async with asyncio.timeout(5):
            reference = await exchange(native, scenario, specialize=False)
            candidate = await exchange(native, scenario, specialize=True)
        assert reference == (expected, 0), (scenario, reference)
        assert candidate == (expected, hits), (scenario, candidate)
        print(scenario, candidate)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        native = build_extension(directory, "async_consumer")
        check_runtime()
        if sys.version_info >= (3, 13):
            verify_observation(native)
        asyncio.run(verify(native))
