# SPDX-License-Identifier: MIT
import array
import math

from suites._registry import stream_length


def transform(source, dest):
    for i in range(len(source)):
        dest[i] = source[i] * 1.25 + 0.5


def stream(seed, n, code, regime):
    if code in ('d', 'f'):
        data = array.array(code, ((seed % 4093 + i % 97) * 0.125 for i in range(n * (2 if regime == 'strided_2d' else 1))))
        source = memoryview(data)
        if regime == 'hazard_overlap':
            source = memoryview(data)[:-1]
            dest = memoryview(data)[1:]
            transform(source, dest)
            source.release()
            dest.release()
            reverse = memoryview(data)[::-1]
            value = sum(reverse)
            reverse.release()
            return data.tobytes(), value
        if regime == 'strided_2d':
            source = source[::2]
        dest_data = data if regime == 'inplace_alias' else array.array(code, [0.0]) * n
        dest = memoryview(dest_data)
        transform(source, dest)
        source.release()
        dest.release()
        return dest_data.tobytes()
    signed = code.islower()
    data = array.array(code, (((seed + i) % 61) - (30 if signed else 0) for i in range(n)))
    view = memoryview(data)
    for i in range(n):
        view[i] = (view[i] * 3 + 7) % 61
    view.release()
    return data.tobytes()


def narrow(seed):
    results = []
    for code in ('b', 'B', 'h', 'i'):
        results.append(stream(seed, 1024, code, 'pr_core'))
    bitmap = bytearray(128)
    for i in range(1024):
        if (seed + i) % 3:
            bitmap[i >> 3] |= 1 << (i & 7)
    return tuple(results), bytes(bitmap)


def exact_sum(seed):
    data = [(1 << 59) + seed + i for i in range(1024)]
    return sum(data)


def float_sum(seed):
    data = [((i % 17) - 8) * 0.125 + seed * 0.0001 for i in range(1024)]
    mapped = [value * 1.25 + 0.5 for value in data]
    return sum(mapped), sum([1e16, 1.0, -1e16] + mapped)


def prepare(case, seed):
    if case.workload == 'pep3118_narrow_ints_bitmap':
        return lambda seq: narrow(seed + seq)
    if case.workload == 'pylist_int_exact_acc':
        return lambda seq: exact_sum(seed + seq)
    if case.workload == 'pylist_f64_map_seq_sum':
        return lambda seq: float_sum(seed + seq)
    code = {'pep3118_f64': 'd', 'pep3118_f32': 'f'}.get(case.workload, case.workload[-1])
    n = stream_length(case.regime)
    return lambda seq: stream(seed + seq, n, code, case.regime)


def prepare_cpp(case, seed, peer):
    if case.workload == 'pep3118_narrow_ints_bitmap':
        return lambda seq: peer.pep3118_narrow_ints_bitmap(seed + seq)
    if case.workload == 'pylist_f64_map_seq_sum':
        return lambda seq: peer.pylist_f64_map_seq_sum(seed + seq)
    code = 'f' if case.workload == 'pep3118_f32' else 'd'
    n = stream_length(case.regime)
    return lambda seq: peer.pep3118_stream(seed + seq, n, code, case.regime)


def hot_targets(case, target):
    """Return explicit hot Python functions executed by strip_simd cases."""
    name = case.workload
    if name == 'pep3118_narrow_ints_bitmap':
        return (narrow, stream)
    if name == 'pylist_int_exact_acc':
        return (exact_sum,)
    if name == 'pylist_f64_map_seq_sum':
        return (float_sum,)
    return (stream, transform)


def verify(case, before, after, capabilities):
    if case.number == 40:
        assert after['cutpoint_hits'] == before['cutpoint_hits']
    if case.number in (33, 34, 35, 37, 38, 39) and capabilities.slice_enabled('strip_simd'):
        expected = {37: 'V16_STRIP_MODE_INPLACE_SIMD', 38: 'V16_STRIP_MODE_HAZARD_SCALAR',
                    39: 'V16_STRIP_MODE_STRIDED_GATHER'}.get(case.number, 'V16_STRIP_MODE_FULL_SIMD')
        assert after['strip_mode'] == expected
