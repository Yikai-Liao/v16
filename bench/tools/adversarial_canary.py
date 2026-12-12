# SPDX-License-Identifier: MIT
import argparse
import ast
import copy
import importlib
import inspect
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from suites._registry import canonical


class Rename(ast.NodeTransformer):
    def __init__(self, names):
        self.names = names

    def visit_Name(self, node):
        if node.id in self.names:
            node.id = 'canary_local_' + node.id
        return node

    def visit_FunctionDef(self, node):
        return node

    visit_AsyncFunctionDef = visit_ClassDef = visit_Lambda = visit_FunctionDef


class Perturb(ast.NodeTransformer):
    def __init__(self, mode):
        self.mode = mode

    def visit_FunctionDef(self, node):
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


def variants(module, fn):
    source = ast.parse(inspect.getsource(fn))
    assert not fn.__code__.co_freevars, 'target must be a module function'
    results = []
    for mode in ('strip_annotations', 'rename_locals', 'pad_loop_locals', 'sibling_subclasses'):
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


def main():
    parser = argparse.ArgumentParser(description='D19 four semantic-preserving AST perturbations')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--module', default='suites.object_layout_sroa')
    parser.add_argument('--function', default='chain')
    args = parser.parse_args()
    modes = ('strip_annotations', 'rename_locals', 'pad_loop_locals', 'sibling_subclasses')
    if args.dry_run:
        print(json.dumps({'dry_run': True, 'variants': modes, 'seeds': [1, 99991]}))
        return 0
    import v16
    module = importlib.import_module(args.module)
    fn = getattr(module, args.function)
    transformed = variants(module, fn)
    v16.enable(warmup=2)
    outputs = []
    for seed in (1, 99991):
        with v16.disabled():
            expected = canonical(fn(seed))
        for mode, variant in transformed:
            with v16.disabled():
                assert canonical(variant(seed)) == expected, (mode, seed, 'baseline')
            for _ in range(3):
                assert canonical(variant(seed)) == expected, (mode, seed, 'v16')
        outputs.append(expected)
    assert outputs[0] != outputs[1], 'seed sensitivity'
    print(json.dumps({'ok': True, 'variants': modes, 'seeds': [1, 99991]}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
