# SPDX-License-Identifier: MIT
import math
import pathlib
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "awfy"))
import bounce as awfy_bounce_mod
import deltablue as awfy_deltablue_mod
import nbody as awfy_nbody_mod
import som.random as awfy_random_mod
import storage as awfy_storage_mod
import towers as awfy_towers_mod
def _eval_a(i, j) :
    ij = i + j
    return 1.0 / (ij * (ij + 1) * 0.5 + i + 1.0)


def _eval_a_times_u(u, out, n) :
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += _eval_a(i, j) * u[j]
        out[i] = s


def _eval_at_times_u(u, out, n) :
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += _eval_a(j, i) * u[j]
        out[i] = s


def run_spectral_norm(n, u0) :
    u = [u0 + (i & 7) * 0.03125 for i in range(n)]
    v = [0.0] * n
    tmp = [0.0] * n
    for _ in range(4):
        _eval_a_times_u(u, tmp, n)
        _eval_at_times_u(tmp, v, n)
        _eval_a_times_u(v, tmp, n)
        _eval_at_times_u(tmp, u, n)
    v_bv = 0.0
    vv = 0.0
    for i in range(n):
        v_bv += u[i] * v[i]
        vv += v[i] * v[i]
    return (math.sqrt(v_bv / vv), v_bv)


def _make_jacobi_pair(
    n, bias_a, bias_b
) :
    a = [[(i * (j + 2.0) + bias_a) / n for j in range(n)] for i in range(n)]
    b = [[(i * (j + 3.0) + bias_b) / n for j in range(n)] for i in range(n)]
    return (a, b)


def run_jacobi_2d_inplace(
    a, b, steps
) :
    n = len(a)
    for _ in range(steps):
        for i in range(1, n - 1):
            ai = a[i]
            aim1 = a[i - 1]
            aip1 = a[i + 1]
            bi = b[i]
            for j in range(1, n - 1):
                bi[j] = 0.2 * (ai[j] + ai[j - 1] + ai[j + 1] + aip1[j] + aim1[j])
        for i in range(1, n - 1):
            ai = a[i]
            bi = b[i]
            bim1 = b[i - 1]
            bip1 = b[i + 1]
            for j in range(1, n - 1):
                ai[j] = 0.2 * (bi[j] + bi[j - 1] + bi[j + 1] + bip1[j] + bim1[j])


def _fold_jacobi_caller_grids(
    a, b
) :
    n = len(a)
    acc_a = 0.0
    acc_b = 0.0
    for i in range(1, n - 1):
        ra = a[i]
        rb = b[i]
        wi = i * 0.03125 + 0.5
        for j in range(1, n - 1):
            w = wi + (j & 7) * 0.0625
            acc_a += ra[j] * w
            acc_b += rb[j] * (w + 0.125)
    return (acc_a, acc_b)


def _make_py_tree(depth, item):
    if depth == 0:
        return (item, None, None)
    return (item, _make_py_tree(depth - 1, item * 2 - 1), _make_py_tree(depth - 1, item * 2))


def _check_py_tree(node) :
    item, left, right = node
    if left is None:
        return item
    return item + _check_py_tree(left) - _check_py_tree(right)


def run_fannkuch_redux(n, rot, swap_token) :
    perm1 = [(i + rot) % n for i in range(n)]
    s0 = swap_token % n
    s1 = (s0 + 1 + ((swap_token >> 3) % (n - 1))) % n
    perm1[s0], perm1[s1] = perm1[s1], perm1[s0]
    weight = swap_token * 17 + 3
    count = [0] * n
    max_flips = 0
    checksum = 0
    prefix_trace = 0
    visited = 0
    r = n
    sign = 1
    while True:
        while r != 1:
            count[r - 1] = r
            r -= 1
        perm = perm1[:]
        f = perm[0]
        flips = 0
        if f != 0:
            while f != 0:
                perm[: f + 1] = perm[f::-1]
                flips += 1
                f = perm[0]
            if flips > max_flips:
                max_flips = flips
            checksum += flips if sign > 0 else -flips
        if visited < 64:
            prefix_trace = (
                (prefix_trace * 131) + flips * weight + perm1[s1]
            ) & 0x3FFFFFFFFFFFFFFF
        visited += 1
        while True:
            if r == n:
                return (checksum, prefix_trace, max_flips)
            p0 = perm1[0]
            i = 0
            while i < r:
                perm1[i] = perm1[i + 1]
                i += 1
            perm1[r] = p0
            count[r] -= 1
            if count[r] > 0:
                break
            r += 1
        sign = -sign


def _run_deltablue_verified(n, init_val) :
    # Full n-variable equality chain (all 100 propagation steps folded)
    c_planner = awfy_deltablue_mod._Planner()
    variables = [awfy_deltablue_mod._Variable() for _ in range(n + 1)]
    for i in range(n):
        awfy_deltablue_mod._EqualityConstraint(
            variables[i], variables[i + 1], awfy_deltablue_mod._REQUIRED, c_planner
        )
    awfy_deltablue_mod._StayConstraint(
        variables[n], awfy_deltablue_mod._STRONG_DEFAULT, c_planner
    )
    edit_c = awfy_deltablue_mod._EditConstraint(
        variables[0], awfy_deltablue_mod._PREFERRED, c_planner
    )
    edit_v = awfy_deltablue_mod.vector_with(edit_c)
    plan = c_planner.extract_plan_from_constraints(edit_v)
    chain_acc = 0
    v0 = variables[0]
    vn = variables[n]
    for step in range(100):
        v0.value = init_val + step * 3
        plan.execute()
        chain_acc = (chain_acc * 131 + int(vn.value)) & 0x7FFFFFFFFFFFFFFF
    edit_c.destroy_constraint(c_planner)

    # Full n-variable forward/backward scale+offset projection network
    p_planner = awfy_deltablue_mod._Planner()
    dests = awfy_deltablue_mod.Vector()
    offset_init = 1_000 + init_val * 10
    scale = awfy_deltablue_mod._Variable(10)
    offset = awfy_deltablue_mod._Variable(offset_init)
    src = None
    dst = None
    for i in range(1, n + 1):
        src = awfy_deltablue_mod._Variable(i + (init_val & 31))
        dst = awfy_deltablue_mod._Variable(i)
        dests.append(dst)
        awfy_deltablue_mod._StayConstraint(
            src, awfy_deltablue_mod._DEFAULT, p_planner
        )
        awfy_deltablue_mod._ScaleConstraint(
            src, scale, offset, dst, awfy_deltablue_mod._REQUIRED, p_planner
        )
    assert src is not None and dst is not None
    p_planner.change(src, 17 + (init_val & 15))
    fwd_dst = int(dst.value)
    bwd_target = offset_init + (5 + (init_val & 7)) * 10
    p_planner.change(dst, bwd_target)
    bwd_src = int(round(src.value))

    proj_acc = 0
    p_planner.change(scale, 5)
    for i in range(n):
        proj_acc = (
            proj_acc * 257 + int(round(dests.at(i).value))
        ) & 0x7FFFFFFFFFFFFFFF
    p_planner.change(offset, 2_000 + init_val * 5)
    for i in range(n):
        proj_acc = (
            proj_acc * 257 + int(round(dests.at(i).value))
        ) & 0x7FFFFFFFFFFFFFFF
    return (chain_acc, proj_acc, fwd_dst * 1_000 + bwd_src)



def bounce(seed):
    rng = awfy_random_mod.Random()
    rng._seed = seed & 65535
    balls = [awfy_bounce_mod.Ball(rng) for _ in range(100)]
    count = 0
    for _ in range(40):
        for ball in balls:
            count += ball.bounce()
    return count, tuple((ball._x, ball._y) for ball in balls)


def towers(seed):
    tower = awfy_towers_mod.Towers()
    tower._piles = [None, None, None]
    disks = 10 + (seed & 1)
    tower._build_tower_at(0, disks)
    tower._moves_done = 0
    tower._move_disks(disks, 0, 1)
    node = tower._piles[1]
    sizes = []
    while node:
        sizes.append(node.size)
        node = node.next
    return tower._moves_done, tuple(sizes), seed


def mandelbrot(seed):
    from mandelbrot import Mandelbrot
    return Mandelbrot._mandelbrot(32 + seed % 13), seed


def nbody(seed):
    system = awfy_nbody_mod.NBodySystem()
    dt = 0.01 + (seed % 17) * 0.00001
    for _ in range(64):
        system.advance(dt)
    return system.energy(), seed


def binarytrees(seed):
    root = _make_py_tree(8, seed)
    return _check_py_tree(root)


def jacobi(seed):
    n = 18
    a, b = _make_jacobi_pair(n, seed * 0.0001, seed * 0.0002)
    run_jacobi_2d_inplace(a, b, 4)
    return tuple(a), tuple(b)


def prepare(case, seed):
    name = case.workload
    if name == 'awfy_deltablue':
        return lambda seq: _run_deltablue_verified(50, seed + seq)
    if name == 'awfy_bounce':
        return lambda seq: bounce(seed + seq)
    if name == 'awfy_towers':
        return lambda seq: towers(seed + seq)
    if name == 'awfy_mandelbrot':
        return lambda seq: mandelbrot(seed + seq)
    if name == 'clbg_nbody':
        return lambda seq: nbody(seed + seq)
    if name == 'clbg_spectral_norm':
        return lambda seq: run_spectral_norm(24, 1.0 + (seed + seq) * 0.0001)
    if name == 'clbg_binarytrees':
        return lambda seq: binarytrees(seed + seq)
    if name == 'clbg_fannkuch':
        return lambda seq: run_fannkuch_redux(6, (seed + seq) % 6, seed + seq)
    if name == 'polybench_jacobi2d':
        return lambda seq: jacobi(seed + seq)
    module_name = name.removeprefix('awfy_')
    if module_name in ('list', 'sieve', 'queens', 'storage'):
        import importlib
        module = importlib.import_module(module_name)
        cls = getattr(module, module_name.title())
        return lambda seq: (cls().benchmark(), seed + seq)
    if name == 'polybench_gemm':
        return lambda seq: gemm(seed + seq)
    if name == 'clbg_fasta':
        return lambda seq: fasta(seed + seq)
    if name == 'awfy_permute':
        return lambda seq: permutations(seed + seq)
    return lambda seq: richards(seed + seq)


def prepare_cpp(case, seed, peer):
    fn = getattr(peer, case.workload)
    return lambda seq: fn(seed + seq)


def gemm(seed):
    n = 16
    a = [[(i + j + seed) * 0.125 for j in range(n)] for i in range(n)]
    return [[sum(a[i][k] * a[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def fasta(seed):
    alphabet = 'acgt'
    value = seed
    out = []
    for _ in range(1024):
        value = (value * 3877 + 29573) % 139968
        out.append(alphabet[value % 4])
    return ''.join(out)


def permutations(seed):
    import itertools
    return sum(sum((i + 1) * value for i, value in enumerate(p)) for p in itertools.permutations(range(seed, seed + 6)))


def richards(seed):
    queues = [[seed + i] for i in range(6)]
    for i in range(4096):
        item = queues[i % 6].pop(0) if queues[i % 6] else seed + i
        queues[(i + 1) % 6].append(item + i)
    return tuple(tuple(q) for q in queues)


def hot_targets(case, target):
    """Return explicit hot Python functions executed by canonical_suites cases."""
    name = case.workload
    table = {
        'awfy_deltablue': (_run_deltablue_verified,),
        'awfy_bounce': (bounce, awfy_bounce_mod.Ball.bounce),
        'awfy_towers': (towers, awfy_towers_mod.Towers._move_disks, awfy_towers_mod.Towers._build_tower_at),
        'clbg_nbody': (nbody, awfy_nbody_mod.NBodySystem.advance, awfy_nbody_mod.NBodySystem.energy),
        'clbg_spectral_norm': (run_spectral_norm, _eval_a, _eval_a_times_u, _eval_at_times_u),
        'clbg_binarytrees': (binarytrees, _make_py_tree, _check_py_tree),
        'clbg_fannkuch': (run_fannkuch_redux,),
        'polybench_jacobi2d': (jacobi, _make_jacobi_pair, run_jacobi_2d_inplace),
        'polybench_gemm': (gemm,),
        'clbg_fasta': (fasta,),
        'awfy_permute': (permutations,),
        'awfy_richards': (richards,),
    }
    if name in table:
        return table[name]
    if name == 'awfy_mandelbrot':
        from mandelbrot import Mandelbrot
        return (mandelbrot, Mandelbrot._mandelbrot)
    module_name = name.removeprefix('awfy_')
    if module_name in ('list', 'sieve', 'queens', 'storage'):
        import importlib
        module = importlib.import_module(module_name)
        cls = getattr(module, module_name.title())
        return (cls.benchmark,)
    return ()


def verify(case, before, after, capabilities):
    if case.number == 52:
        assert after['recompile_epoch'] <= 2
    if case.number == 57:
        assert after['rc_ops_survived'] == 0
