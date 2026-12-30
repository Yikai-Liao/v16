# SPDX-License-Identifier: MIT
import array
import gc
import struct
import sys
import threading


class _StdlibCExtPeer:
    """Thread-safe stdlib C-extension PEP 3118 fallback when optional C++ `_bench_ref` is absent."""

    @staticmethod
    def c_boundary_mix_window(buf, start, count, acc):
        with memoryview(buf) as view:
            n = len(view)
            if start >= n:
                return acc
            end = min(n, start + count)
            u = acc & 0xFFFFFFFFFFFFFFFF
            with view[start:end] as sub:
                for (x,) in struct.iter_unpack('@q', sub):
                    u = (
                        u * 6364136223846793005
                        + (x & 0xFFFFFFFFFFFFFFFF)
                        + 1442695040888963407
                    ) & 0x7FFFFFFFFFFFFFFF
            return u


class Node:
    def __init__(self, value):
        self.value = value


def callee(value):
    return value * 3 + 1


def caller(value):
    total = 0
    for i in range(1024):
        total += callee(value + i)
    return total


class ThreadWork:
    def __init__(self, case, seed):
        try:
            from v16 import _bench_ref
            self.peer = _bench_ref
        except ImportError:
            self.peer = _StdlibCExtPeer
        self.case, self.seed = case, seed
        self.nodes = tuple(Node(seed + i) for i in range(1024))
        self.shared = [0] * 4
        self.mapping = {}
        self.barrier = threading.Barrier(5)
        self.done = threading.Barrier(5)
        self.seq = 0
        self.stop = False
        self.results = [None] * 4
        self.errors = [None] * 4
        self.threads = []
        if case.execution != 'serial':
            count = int(case.execution[1:])
            self.barrier = threading.Barrier(count + 1)
            self.done = threading.Barrier(count + 1)
            for worker in range(count):
                thread = threading.Thread(target=self.worker, args=(worker, count), daemon=True)
                thread.start()
                self.threads.append(thread)

    def chunk(self, shard):
        value = self.seed + self.seq + shard * 17
        name = self.case.workload
        if name == 'ft_thread_owned_elision':
            values = [value + i for i in range(1024)]
            return sum(callee(x) for x in values)
        if name == 'ft_shared_readonly_ic':
            return sum(node.value + self.seq + shard for node in self.nodes)
        if name == 'ft_shared_critical_suspend':
            total = 0
            for i in range(1024):
                self.shared[shard] = value + i
                self.mapping[(shard, i)] = value + i
                total += self.mapping.pop((shard, i))
            return total
        if name == 'ft_c_ext_boundary_mix':
            data = array.array('q', (value + i for i in range(1024)))
            view = memoryview(data)
            result = self.peer.c_boundary_mix_window(view, 0, len(view), 0)
            view.release()
            return result
        if shard == 3:
            gc.collect()
        return caller(value)

    def worker(self, worker, count):
        while True:
            self.barrier.wait()
            if self.stop:
                return
            try:
                for shard in range(worker, 4, count):
                    self.results[shard] = self.chunk(shard)
            except BaseException as exc:
                self.errors[worker] = exc
            self.done.wait()

    def __call__(self, seq):
        assert not sys._is_gil_enabled()
        self.seq = seq
        if self.threads:
            self.barrier.wait()
            self.done.wait()
            for error in self.errors:
                if error:
                    raise error
        else:
            for shard in range(4):
                self.results[shard] = self.chunk(shard)
        return tuple(self.results)

    def close(self):
        if self.threads:
            self.stop = True
            self.barrier.wait()
            for thread in self.threads:
                thread.join()
            self.threads = []


def prepare(case, seed):
    return ThreadWork(case, seed)


def hot_targets(case, target):
    """Return explicit hot Python functions executed by ThreadWork."""
    return (ThreadWork.__call__, ThreadWork.chunk, callee, caller)


def verify(case, before, after, capabilities):
    assert capabilities.abi == 'ft' and not sys._is_gil_enabled()
    if case.number == 49 and capabilities.slice_enabled('free_threading_315t'):
        assert after['rc_ops_survived'] >= 1
