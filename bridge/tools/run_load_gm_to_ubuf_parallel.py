#!/usr/bin/env python3
"""Run GM/UB DMA numerical and contract cases in parallel."""
import ast
from dataclasses import dataclass
import json
import os
import re
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import run_copy_ubuf_to_cbuf_2d_parallel as runner

TEST = runner.TEST.with_name('test_load_gm_to_ubuf_2d.py')
DTYPES = {'bfloat16_t': 'bf16', 'half': 'f16', 'float': 'f32',
          'int16_t': 'i16', 'int32_t': 'i32', 'int64_t': 'i64', 'int8_t': 'i8'}


def definitions(path, names, namespace):
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [node for node in tree.body if
             isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
             or isinstance(node, ast.Assign) and any(
                 isinstance(target, ast.Name) and target.id in names
                 for target in node.targets)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)


def catalog(path):
    # Read only metadata; do not import Torch, Triton or runtime kernels.
    namespace = {'dataclass': dataclass, '__name__': __name__,
                 'torch': SimpleNamespace(dtype=object, **{name: name for name in
                     ('bfloat16', 'float16', 'float32', 'int16', 'int32', 'int64', 'int8')})}
    definitions(path.parent / 'dma_test_utils.py',
                {'Instance', 'INSTANCES', 'Config', 'CONFIGS'}, namespace)
    definitions(path.parent / 'dma_contract_utils.py',
                {'Contract', 'SINGLETON', 'PADDING', 'LAYOUT_LOAD', 'LAYOUT_STORE',
                 'ATOMIC', 'LARGE_SPLIT', 'contract_cases'}, namespace)
    definitions(path, {'INSTANCE_CASES', 'SHAPE_CASES', 'STRIDED_REPLACEMENT',
                       'STRIDED_REPLACEMENT_INSTANCES', 'TEST_CASES', 'CONTRACT_CASES'}, namespace)
    rank = int(re.search(r'_(\d)d\.py$', path.name)[1])
    family = path.stem.removeprefix('test_').rsplit('_', 1)[0]
    cases = []
    for table, prefix in (('TEST_CASES', ''), ('CONTRACT_CASES', 'contract-')):
        for instance, config in namespace[table]:
            cases.append((f'{family}_{rank}d_{instance.suffix}', prefix + config.name))
    return cases


def pytest_node(test_file, case):
    suffix = re.split(r'_\dd_', case[0], maxsplit=1)[1]
    shape = case[1]
    contract = shape.startswith('contract-')
    direction = 'store' if case[0].startswith('store_') else 'load'
    function = f'test_{direction}_' + ('contract' if contract else 'native_instance')
    shape = shape.removeprefix('contract-')
    return f'{test_file}::{function}[{DTYPES[suffix]}-{shape}]'


def prepare_env(env, directory):
    # Preserve the existing compiler wrapper and capture this exact compilation.
    compiler = Path(env['TRITON_NPU_COMPILER_PATH'])
    if compiler.is_dir():
        compiler = compiler / 'bishengir-compile'
    capture = directory / 'evidence/post-hivm-to-standard.mlir'
    launcher = directory / 'load-compiler'
    launcher.mkdir()
    wrapper = launcher / 'bishengir-compile'
    wrapper.write_text(
        f'#!{sys.executable}\n'
        'import subprocess, sys\nfrom pathlib import Path\n'
        'arguments = [arg for arg in sys.argv[1:] if not '
        'arg.startswith(("--bishengir-print-ir-before=", "--bishengir-print-ir-after=", "--mlir-print-ir-after-failure"))]\n'
        f'command = [{str(compiler)!r}, *arguments, '
        '"--mlir-print-ir-before=convert-hivm-to-std", '
        '"--mlir-print-ir-after=convert-hivm-to-std"]\n'
        'result = subprocess.run(command, stderr=subprocess.PIPE)\n'
        'sys.stderr.buffer.write(result.stderr)\n'
        'if result.returncode == 0:\n'
        f'    Path({str(capture)!r}).write_bytes(result.stderr)\n'
        'raise SystemExit(result.returncode)\n')
    wrapper.chmod(0o700)
    env.update(TRITON_NPU_COMPILER_PATH=str(launcher),
               TEMPLATE_TEST_NATIVE_IR_FILE=str(capture),
               PATH=str(launcher) + os.pathsep + env.get('PATH', ''))


def verdict(directory, returncode, case, flow, timed_out=False, expected_node=None):
    if timed_out or returncode:
        return 'FAIL', 'timeout' if timed_out else f'msprof exit {returncode}'
    try:
        if (directory / 'pytest-exit.txt').read_text().strip() != '0':
            return 'FAIL', 'pytest failed; see run.log'
        tests = ET.parse(directory / 'pytest.xml').findall('.//testcase')
        if (len(tests) != 1 or tests[0].get('name') != expected_node or
                any(tests[0].find(tag) is not None for tag in ('failure', 'error', 'skipped'))):
            return 'FAIL', 'expected exactly one passing pytest case'
        evidence = json.loads((directory / 'evidence/pass.json').read_text())
        # Native singleton-axis lowering intentionally collapses rank 3 to 2.
        target = case[0].replace('_3d_', '_2d_') if case[1] == 'contract-singleton' else case[0]
        symbol = ('__pto_' if flow == 'ptoas' else '') + target
        if evidence.get('selected_symbol') != symbol or evidence.get('numerical') != 'pass':
            return 'FAIL', 'missing exact selection/numerical proof'
        if case[1].startswith('contract-') and evidence.get('contract') != 'verified':
            return 'FAIL', 'missing contract proof'
        if 'All task success.' not in (directory / 'run.log').read_text(errors='replace'):
            return 'FAIL', 'profiler did not report successful completion'
    except (OSError, ValueError, ET.ParseError) as error:
        return 'FAIL', f'missing or invalid result evidence: {error}'
    return 'PASS', symbol


if __name__ == '__main__':
    runner.verdict = verdict
    raise SystemExit(runner.main(test=TEST, catalog_fn=catalog, node_fn=pytest_node,
                                body_op=lambda case: ('pto.mte_ub_gm' if case[0].startswith('store_')
                                                      else 'pto.copy_gm_to_ubuf'),
                                output_family='load-gm-to-ubuf', description=__doc__,
                                prepare_env=prepare_env, rank_choices=(1, 2, 3)))
