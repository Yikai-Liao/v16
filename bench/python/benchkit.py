# SPDX-License-Identifier: BSD-2-Clause
"""Zero-dependency Python 3.10+ worker SDK speaking benchkit.ipc.v1."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol


def hex_digest_bytes(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=8).hexdigest()


@dataclass
class VerifyResult:
    ok: bool
    digest: str
    aux: dict[str, float] = field(default_factory=dict)
    peak_extra_bytes: int | None = None
    rss_bytes: int | None = None
    counters: dict[str, float] = field(default_factory=dict)
    error: str = ""


class Kernel(Protocol):
    def restore(self, batch: int) -> None: ...
    def run_batch(self, batch: int) -> None: ...
    def verify(self, batch: int) -> VerifyResult: ...


@dataclass
class CaseDef:
    id: str
    operation: str
    axes: dict[str, str]
    work_units: int
    columns: list[str]
    prepare: Callable[[str, int], Kernel]
    unit: str = "calls"


class Registry:
    def __init__(self, flags: str = "release") -> None:
        self._cases: list[CaseDef] = []
        self._flags = flags

    def add_case(self, case: CaseDef) -> None:
        self._cases.append(case)

    def run_cli(self, argv: list[str] | None = None) -> int:
        args = argv if argv is not None else sys.argv[1:]
        if "--worker" in args:
            return self._serve_ipc()
        return self._run_smoke()

    def _run_smoke(self) -> int:
        for case in self._cases:
            for col in case.columns:
                kernel = case.prepare(col, 1)
                kernel.restore(1)
                t0 = time.perf_counter_ns()
                kernel.run_batch(1)
                ns = max(1, time.perf_counter_ns() - t0)
                vr = kernel.verify(1)
                if not vr.ok:
                    sys.stderr.write(f"[FAIL] {case.id} ({col}): {vr.error}\n")
                    return 1
                print(f"[OK] {case.id} [{col}] {ns} ns digest={vr.digest}")
        return 0

    def _serve_ipc(self) -> int:
        prepared: Kernel | None = None
        prepared_case: CaseDef | None = None
        by_id = {c.id: c for c in self._cases}

        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError("IPC request must be a JSON object")
                action = req.get("action")
                if action == "info":
                    reply: dict[str, object] = {
                        "language": "python",
                        "compiler": f"{platform.python_implementation()} {platform.python_version()}",
                        "flags": self._flags,
                        "isa": platform.machine().lower() or "generic",
                    }
                elif action == "list":
                    reply = {
                        "cases": [
                            {
                                "id": c.id,
                                "operation": c.operation,
                                "axes": c.axes,
                                "work_units": c.work_units,
                                "unit": c.unit,
                                "columns": c.columns,
                            }
                            for c in self._cases
                        ]
                    }
                elif action == "prepare":
                    cid = req.get("case_id")
                    col = req.get("column")
                    seed = req.get("seed", 1)
                    if not isinstance(cid, str) or cid not in by_id:
                        raise ValueError(f"Unknown case_id: {cid}")
                    if not isinstance(col, str) or col not in by_id[cid].columns:
                        raise ValueError(f"Unsupported column: {col}")
                    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 1:
                        raise ValueError("seed must be an integer >= 1")
                    prepared_case = by_id[cid]
                    prepared = prepared_case.prepare(col, seed)
                    reply = {
                        "id": cid,
                        "work_units": prepared_case.work_units,
                        "ready": True,
                    }
                elif action == "batch":
                    if prepared is None or prepared_case is None:
                        raise RuntimeError("batch called before prepare")
                    if req.get("case_id") != prepared_case.id:
                        raise ValueError("batch case_id does not match prepared case")
                    batch = req.get("batch")
                    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
                        raise ValueError("batch must be an integer >= 1")
                    prepared.restore(batch)
                    t0 = time.perf_counter_ns()
                    prepared.run_batch(batch)
                    elapsed_ns = max(1, time.perf_counter_ns() - t0)
                    vr = prepared.verify(batch)
                    if not vr.ok:
                        raise RuntimeError(f"Verification failed: {vr.error}")
                    for k, v in vr.aux.items():
                        if not math.isfinite(v):
                            raise ValueError(f"Non-finite aux metric: {k}")
                    reply = {
                        "elapsed_ns": elapsed_ns,
                        "batch": batch,
                        "work_units_per_call": prepared_case.work_units,
                        "digest": vr.digest.lower(),
                        "verified": True,
                        "aux": vr.aux,
                    }
                    if (
                        vr.peak_extra_bytes is not None
                        or vr.rss_bytes is not None
                        or vr.counters
                    ):
                        res: dict[str, object] = {}
                        if vr.peak_extra_bytes is not None:
                            res["peak_extra_bytes"] = vr.peak_extra_bytes
                        if vr.rss_bytes is not None:
                            res["rss_bytes"] = vr.rss_bytes
                        if vr.counters:
                            for ck, cv in vr.counters.items():
                                if not math.isfinite(cv):
                                    raise ValueError(f"Non-finite counter: {ck}")
                            res["counters"] = vr.counters
                        reply["resources"] = res
                else:
                    raise ValueError(f"Unknown IPC action: {action}")
                sys.stdout.write(json.dumps(reply, allow_nan=False) + "\n")
                sys.stdout.flush()
            except Exception as exc:  # noqa: BLE001 - top-level IPC error serializer
                sys.stdout.write(json.dumps({"error": str(exc)}, allow_nan=False) + "\n")
                sys.stdout.flush()
                return 1
        return 0
