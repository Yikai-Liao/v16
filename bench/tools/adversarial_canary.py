# SPDX-License-Identifier: MIT
import argparse
import ast
import copy
import importlib
import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from suites._registry import IS_PRIM_ENGINE, canonical

DEFAULT_TARGETS = (
    ('suites.object_layout_sroa', 'chain'),
    ('suites.object_layout_sroa', 'slotted'),
    ('suites.scalar_algebra', 'int64_multiword_mix'),
    ('suites.scalar_algebra', 'branch_join'),
    ('suites.container_bytes_str', 'bitstream'),
)


class Rename(ast.NodeTransformer):
    """Rename local variable bindings to fresh identifiers without altering program semantics."""

    def __init__(self, names):
        """Initialize the local-name rewriter with eligible local slot names."""
        self.names = names

    def visit_Name(self, node):
        """Rewrite matching local variable references."""
        if node.id in self.names:
            node.id = 'canary_local_' + node.id
        return node

    def visit_FunctionDef(self, node):
        """Skip nested function definitions."""
        return node

    visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = visit_FunctionDef


class Perturb(ast.NodeTransformer):
    """Apply semantic-preserving AST perturbations (annotation stripping or cold slot padding)."""

    def __init__(self, mode):
        """Initialize perturbation mode."""
        self.mode = mode

    def visit_FunctionDef(self, node):
        """Transform top-level target function definition."""
        if self.mode == 'strip_annotations':
            node.returns = None
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                        *([node.args.vararg] if node.args.vararg else []),
                        *([node.args.kwarg] if node.args.kwarg else [])):
                arg.annotation = None
        body, nodes = list(node.body), []
        while body:
            child = body.pop()
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                nodes.append(child)
                body.extend(ast.iter_child_nodes(child))
        if self.mode == 'pad_loop_locals' and any(isinstance(n, (ast.For, ast.While, ast.AsyncFor))
                                                  for n in nodes):
            node.body.append(ast.If(test=ast.Constant(False), body=[ast.Assign(
                targets=[ast.Name(id=f'canary_cold_{i}', ctx=ast.Store())], value=ast.Constant(i))
                for i in range(65)], orelse=[]))
        return node


def applicable_modes(module, fn):
    """Return all D19 AST perturbation modes applicable to (module, fn)."""
    has_classes = any(isinstance(cls, type) and cls.__module__ == module.__name__
                      for cls in module.__dict__.values())
    modes = ['strip_annotations', 'rename_locals', 'pad_loop_locals']
    if has_classes:
        modes.append('sibling_subclasses')
    return tuple(modes)


def variants(module, fn):
    """Compile all applicable semantic-preserving AST variants of fn."""
    source = ast.parse(inspect.getsource(fn))
    assert not fn.__code__.co_freevars, 'target must be a module function'
    results = []
    for mode in applicable_modes(module, fn):
        tree = copy.deepcopy(source)
        namespace = dict(module.__dict__)
        if mode == 'rename_locals':
            locals_ = set(fn.__code__.co_varnames[fn.__code__.co_argcount + fn.__code__.co_kwonlyargcount:])
            locals_ &= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            locals_ -= {arg.arg for arg in ast.walk(tree) if isinstance(arg, ast.arg)}
            locals_ -= set(fn.__code__.co_cellvars) | set(fn.__code__.co_freevars)
            rename = Rename(locals_)
            tree.body[0].body = [rename.visit(statement) for statement in tree.body[0].body]
        elif mode == 'sibling_subclasses':
            classes = [name for name, cls in module.__dict__.items() if isinstance(cls, type)
                       and cls.__module__ == module.__name__]
            assert classes, 'target module must contain a user-defined class'
            for name in classes:
                for i in range(2):
                    tree.body.extend(ast.parse(f'class CanarySibling{i}_{name}({name}):\n    pass').body)
        else:
            tree = Perturb(mode).visit(tree)
        exec(compile(ast.fix_missing_locations(tree), f'<adversarial:{mode}>', 'exec'), namespace)
        results.append((mode, namespace[fn.__name__]))
    return results


def call_args_for(fn, seed):
    """Build deterministic positional arguments matching fn arity."""
    if fn.__code__.co_argcount == 2:
        return (seed, 256)
    return (seed,)


def verify_no_bool_value_baking(v16):
    """Ensure runtime bool argument values from warmup calls are never baked as compile-time constants."""
    def bool_branch_probe(flag: bool, base: int) -> int:
        acc = base
        i = 0
        while i < 64:
            if flag:
                acc += i * 3 + 1
            else:
                acc += i * 2 + 5
            i += 1
        return acc

    before_units = len(v16.debug.compiled_units()) if hasattr(v16, 'debug') else 0
    for _ in range(3):
        with v16.disabled():
            exp_f = bool_branch_probe(False, 17)
        assert bool_branch_probe(False, 17) == exp_f
    info_after_false = v16.inspect(bool_branch_probe)
    assert info_after_false.get('compiled') is True, 'bool_branch_probe failed to compile'

    for step in range(8):
        flag = (step % 2 == 0)
        seed = 100 + step * 7
        with v16.disabled():
            expected = bool_branch_probe(flag, seed)
        got = bool_branch_probe(flag, seed)
        assert got == expected, ('bool_value_baking_parity', flag, seed, got, expected)

    if hasattr(v16, 'debug') and IS_PRIM_ENGINE:
        after_units = len(v16.debug.compiled_units())
        assert after_units - before_units <= 1, (
            f'bool runtime value baking cloned {after_units - before_units} units for a single bool signature'
        )


def check_target(v16, mod_name, fn_name):
    """Verify output parity and specialization invariance across all AST perturbations of mod_name:fn_name."""
    module = importlib.import_module(mod_name)
    fn = getattr(module, fn_name)
    transformed = variants(module, fn)
    outputs = []
    for seed in (1, 99991):
        cargs = call_args_for(fn, seed)
        with v16.disabled():
            expected = canonical(fn(*cargs))
        for _ in range(3):
            assert canonical(fn(*cargs)) == expected, (mod_name, fn_name, 'orig', seed)
        orig_info = v16.inspect(fn)
        for mode, variant in transformed:
            with v16.disabled():
                assert canonical(variant(*cargs)) == expected, (mod_name, fn_name, mode, seed, 'baseline')
            for _ in range(3):
                assert canonical(variant(*cargs)) == expected, (mod_name, fn_name, mode, seed, 'v16')
            var_info = v16.inspect(variant)
            if orig_info.get('compiled') and (IS_PRIM_ENGINE or mode != 'pad_loop_locals'):
                assert var_info.get('compiled') is True, (
                    f'{mod_name}:{fn_name} lost compilation under {mode}: {var_info}'
                )
                if IS_PRIM_ENGINE and mode in ('rename_locals', 'strip_annotations'):
                    om = orig_info.get('compile_metrics') or {}
                    vm = var_info.get('compile_metrics') or {}
                    assert vm.get('guards_in_loop') == om.get('guards_in_loop'), (
                        mod_name, fn_name, mode, 'guards_in_loop', vm, om
                    )
                    assert vm.get('rc_ops_survived') == om.get('rc_ops_survived'), (
                        mod_name, fn_name, mode, 'rc_ops_survived', vm, om
                    )
        outputs.append(expected)
    assert outputs[0] != outputs[1], f'seed sensitivity: {mod_name}:{fn_name}'
    return [m for m, _ in transformed]


def main():
    """Run D19 multi-suite AST perturbation and anti-baking specialization canaries."""
    parser = argparse.ArgumentParser(description='D19 semantic-preserving AST perturbations and specialization invariance')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--module')
    parser.add_argument('--function')
    args = parser.parse_args()
    modes = ('strip_annotations', 'rename_locals', 'pad_loop_locals', 'sibling_subclasses')
    targets = ((args.module, args.function),) if (args.module and args.function) else DEFAULT_TARGETS
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'variants': modes, 'seeds': [1, 99991],
                          'targets': [f'{m}:{f}' for m, f in targets]}))
        return 0
    import v16
    v16.enable(warmup=2)
    checked = {}
    for mod_name, fn_name in targets:
        checked[f'{mod_name}:{fn_name}'] = check_target(v16, mod_name, fn_name)
    verify_no_bool_value_baking(v16)
    print(json.dumps({'ok': True, 'variants': modes, 'seeds': [1, 99991], 'checked': checked}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
