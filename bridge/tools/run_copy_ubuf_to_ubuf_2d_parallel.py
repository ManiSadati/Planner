#!/usr/bin/env python3
"""Run exact UB-to-UB copy cases with the shared parallel copy runner."""
import ast
from dataclasses import dataclass
from types import SimpleNamespace

import run_copy_ubuf_to_cbuf_2d_parallel as runner

TEST = runner.TEST.with_name('test_copy_ubuf_to_ubuf_2d.py')
# Native suffix -> (pytest dtype id, storage bytes). No Torch import is needed
# to enumerate the existing metadata-driven runtime cases.
DTYPES = {
    'bfloat16_t': ('bf16', 2),
    'float': ('f32', 4),
    'half': ('f16', 2),
    'int16_t': ('i16', 2),
    'int32_t': ('i32', 4),
    'int64_t': ('i64', 8),
    'int8_t': ('i8', 1),
    'bool': ('bool', 1),
}
SUFFIXES = {
    1: ('bfloat16_t', 'float', 'half', 'int16_t', 'int32_t', 'int64_t', 'int8_t'),
    2: ('bfloat16_t', 'float', 'half', 'int32_t', 'int8_t', 'bool'),
}


def catalog(path):
    source = path.parent / 'copy_test_utils.py'
    tree = ast.parse(source.read_text(), filename=str(source))
    definitions = [node for node in tree.body if (
        isinstance(node, ast.ClassDef) and node.name in ('UBCase', 'BoolCase')
    ) or (
        isinstance(node, ast.FunctionDef) and node.name == 'ub_cases'
    ) or (
        isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'BOOL_CASES'
            for target in node.targets)
    )]
    # ub_cases needs only torch.empty(...).element_size(), not a tensor.
    storage = SimpleNamespace(empty=lambda *args, dtype: SimpleNamespace(
        element_size=lambda: dtype))
    namespace = {'dataclass': dataclass, 'torch': storage, '__name__': __name__}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), namespace)
    rank = 1 if '_1d.py' in path.name else 2
    cases = []
    for suffix in SUFFIXES[rank]:
        dtype_id, storage_bytes = DTYPES[suffix]
        shapes = (namespace['BOOL_CASES'] if suffix == 'bool' else
                  namespace['ub_cases'](rank, SimpleNamespace(
                      name=dtype_id, dtype=storage_bytes)))
        cases.extend((f'copy_ubuf_to_ubuf_{rank}d_{suffix}', shape.name)
                     for shape in shapes)
    return cases


def pytest_node(test_file, case):
    suffix = case[0].split('_1d_', 1)[-1] if '_1d_' in case[0] else case[0].split('_2d_', 1)[-1]
    dtype_id = DTYPES[suffix][0]
    function = 'test_copy_bool_native_instance' if suffix == 'bool' else 'test_copy_native_instance'
    return f'{test_file}::{function}[{dtype_id}-{case[1]}]'


def body_op(case):
    return 'pto.store' if case[0].endswith('_bool') else 'pto.mte_ub_ub'


if __name__ == '__main__':
    raise SystemExit(runner.main(test=TEST, catalog_fn=catalog,
                                node_fn=pytest_node, body_op=body_op,
                                output_family='copy-ubuf-to-ubuf', description=__doc__))
