#!/usr/bin/env python3
"""Run selected SET2D cases in independent A5 simulators."""
import ast
from dataclasses import dataclass, replace

from run_mmadl1_parallel import DTypeNames, ROOT, main

TEST = (
    ROOT / 'bishengir/test/Integration/PTOASBridge/template_runtime/a5/Cube'
    / 'Set2D/native-instances/test_set_l1_2d_native_instances.py'
)


def catalog(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    definitions = [
        node for node in tree.body
        if (isinstance(node, ast.ClassDef) and node.name in ('InstanceCase', 'ShapeCase'))
        or (isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id in ('INSTANCE_CASES', 'SHAPE_CASES', 'TEST_CASES')
            for target in node.targets
        ))
    ]
    namespace = {
        '__name__': __name__, 'dataclass': dataclass, 'replace': replace,
        'torch': DTypeNames(),
    }
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return [(instance.name, 'shape', shape.name)
            for instance, shape in namespace['TEST_CASES']]


if __name__ == '__main__':
    raise SystemExit(main(test=TEST, catalog_fn=catalog, suite='set2d',
                          filter_prefix='SET2D', sequences=False))
