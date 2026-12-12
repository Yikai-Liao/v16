# SPDX-License-Identifier: MIT
"""Isolated cost comparisons for the async proposal. No V16 implementation."""

import asyncio
from importlib.metadata import version
import json
from statistics import median
import sys
import tempfile
from time import perf_counter_ns

from async_example import build_extension, check_runtime


async def nested(i, depth=7):
    if depth:
        return await nested(i, depth - 1)
    return i + 1


def fastapi_client():
    from fastapi import Depends, FastAPI, Header, Request
    from fastapi.middleware.cors import CORSMiddleware

    print([(name, version(name)) for name in ("fastapi", "starlette", "pydantic")])
    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origins=["https://client.example"])

    async def tenant(x_tenant: int = Header()):
        return x_tenant

    @app.post("/score")
    async def score(request: Request, t: int = Depends(tenant)):
        log = request.scope["events"]
        if log is not None:
            for name in ("function", "inner", "middleware"):
                request.scope[f"fastapi_{name}_astack"].callback(log.append, name)
        return {"tenant": t, "score": request.scope["reduce"](await request.body())}

    async def request(i, size, reduce, log=None, gate=None):
        payload = bytes([i % 251]) * size
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "scheme": "http", "method": "POST", "path": "/score",
            "raw_path": b"/score", "root_path": "", "query_string": b"",
            "events": log, "reduce": reduce,
            "headers": [
                (b"origin", b"https://client.example"), (b"x-tenant", str(i).encode()),
                (b"content-length", str(size).encode()),
            ],
        }
        messages = []

        async def receive():
            return {"type": "http.request", "body": payload, "more_body": False}

        async def send(message):
            messages.append(message)
            if log is not None:
                log.append(message["type"])
            if gate is not None and message["type"] == "http.response.start":
                gate.set_result(None)
                await asyncio.get_running_loop().create_future()

        await app(scope, receive, send)
        return messages

    return request


async def verify_cleanup(request, reduce):
    log = []
    start, body = await request(1, 32, reduce, log)
    assert log == ["function", "http.response.start", "http.response.body", "inner", "middleware"]
    assert (b"access-control-allow-origin", b"https://client.example") in start["headers"]
    assert json.loads(body["body"]) == {"tenant": 1, "score": 32}
    log = []
    gate = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(request(1, 32, reduce, log, gate))
    await asyncio.wait((task, gate), return_when=asyncio.FIRST_COMPLETED)
    if task.done():
        await task
        raise AssertionError("missed backpressure")
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        assert task.cancelled()
    else:
        raise AssertionError("lost cancellation")
    assert log == ["function", "http.response.start", "inner", "middleware"]


async def compare(label, n, reference, candidate, verify, *, evaluator=None):
    ratios = []
    for pair in range(20):
        times = [None, None]
        results = [None, None]
        for arm in ((0, 1) if pair % 2 == 0 else (1, 0)):
            run = (reference, candidate)[arm]
            hook = arm == 1 and evaluator is not None
            if hook:
                evaluator.set_forwarding(True)
            try:
                for i in range(-n // 4, 0):
                    await run(i)
                inputs = range(pair * n, (pair + 1) * n)
                start = perf_counter_ns()
                values = [await run(i) for i in inputs]
                times[arm] = (perf_counter_ns() - start) / n
            finally:
                if hook:
                    evaluator.set_forwarding(False)
            for i, value in zip(inputs, values, strict=True):
                verify(i, value)
            results[arm] = values
        assert results[0] == results[1]
        ratios.append(times[1] / times[0])
        print(label, pair, "ns per call", *times)
    print(label, "median candidate/reference time", median(ratios))


async def run(evaluator, native, fastapi):
    def check_value(i, result):
        assert type(result) is int and result == i + 1

    await compare("forwarding", 16000, nested, nested, check_value, evaluator=evaluator)
    if not fastapi:
        return
    request = fastapi_client()
    async with asyncio.timeout(5):
        for reduce in (sum, native.try_sum):
            await verify_cleanup(request, reduce)
    for size in (32, 4096):
        def reference(i):
            return request(i, size, sum)

        def candidate(i):
            return request(i, size, native.try_sum)

        def verify(i, messages):
            start, body = messages
            assert start["status"] == 200
            assert json.loads(body["body"]) == {"tenant": i, "score": (i % 251) * size}

        if size == 32:
            await compare("POST-forwarding", 256, reference, reference, verify, evaluator=evaluator)
        await compare(f"POST-{size}", 256, reference, candidate, verify)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--fastapi"]):
        raise SystemExit("usage: async_cost.py [--fastapi]")
    with tempfile.TemporaryDirectory() as directory:
        evaluator = build_extension(directory, "async_eval")
        native = build_extension(directory, "async_consumer")
        check_runtime()
        asyncio.run(run(evaluator, native, bool(sys.argv[1:])))
