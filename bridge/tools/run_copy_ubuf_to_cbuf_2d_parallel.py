#!/usr/bin/env python3
"""Run exact floating-point 2D UB-to-L1 copy cases in parallel simulators."""
import argparse
import ast
import asyncio
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

from i64_parallel_utils import ROOT, patterns, select, stop_process

TEST = ROOT / 'bishengir/test/Integration/PTOASBridge/template_runtime/a5/Vector/DMA/native-instances/test_copy_ubuf_to_cbuf_2d.py'
INSTANCES = {
    'copy_ubuf_to_cbuf_1d_int8_t': 'i8',
    'copy_ubuf_to_cbuf_1d_bfloat16_t': 'bf16',
    'copy_ubuf_to_cbuf_1d_half': 'f16',
    'copy_ubuf_to_cbuf_1d_float': 'f32',
    'copy_ubuf_to_cbuf_2d_bfloat16_t': 'bf16',
    'copy_ubuf_to_cbuf_2d_float': 'f32',
    'copy_ubuf_to_cbuf_2d_half': 'f16',
    'copy_ubuf_to_cbuf_2d_float8_e4m3_t': 'f8e4m3',
    'copy_ubuf_to_cbuf_2d_float8_e5m2_t': 'f8e5m2',
}


def catalog(path):
    """Read only case metadata, without importing Torch/Triton or kernels."""
    source = path.parent / 'copy_test_utils.py'
    rank = 1 if '_1d.py' in path.name else 2
    table = f'L1_{rank}D_CASES'
    tree = ast.parse(source.read_text(), filename=str(source))
    definitions = [node for node in tree.body if (
        isinstance(node, ast.ClassDef) and node.name == 'L1Case'
    ) or (
        isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == table
            for target in node.targets)
    )]
    namespace = {'dataclass': dataclass, '__name__': __name__}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), namespace)
    return [(instance, shape.name) for instance in INSTANCES
            if f'_{rank}d_' in instance for shape in namespace[table]
            if not ('_float8_' in instance and
                    shape.name == 'burst4096-single-buffer-checksum')]


def pytest_node(test_file, case):
    return f'{test_file}::test_copy_native_instance[{INSTANCES[case[0]]}-{case[1]}]'


def verdict(directory, returncode, case, flow, timed_out=False, expected_node=None):
    if timed_out:
        return 'FAIL', 'timeout'
    if returncode != 0:
        return 'FAIL', f'msprof exit {returncode}'
    try:
        if (directory / 'pytest-exit.txt').read_text().strip() != '0':
            return 'FAIL', 'pytest failed; see run.log'
        tests = ET.parse(directory / 'pytest.xml').findall('.//testcase')
        expected = expected_node or pytest_node('', case).split('::')[-1]
        if (len(tests) != 1 or tests[0].get('name') != expected or
                any(tests[0].find(tag) is not None for tag in ('failure', 'error', 'skipped'))):
            return 'FAIL', 'expected exactly one passing pytest case'
        evidence = json.loads((directory / 'evidence/pass.json').read_text())
        expected_symbol = ('__pto_' if flow == 'ptoas' else '') + case[0]
        if (evidence.get('selected_symbol') != expected_symbol or
                evidence.get('numerical') != 'pass' or
                evidence.get('descriptor_arguments') != 'verified'):
            return 'FAIL', 'missing exact selection/numerical/descriptor proof'
        log = (directory / 'run.log').read_text(errors='replace')
        if 'All task success.' not in log:
            return 'FAIL', 'profiler did not report successful completion'
    except (OSError, ValueError, ET.ParseError) as error:
        return 'FAIL', f'missing or invalid result evidence: {error}'
    return 'PASS', expected_symbol


async def execute(case, index, args, output, semaphore):
    async with semaphore:
        label = '-'.join(case)
        directory = output / f'{index:04d}-{label}'
        directory.mkdir(mode=0o700)
        env = os.environ.copy()
        for name in ('PYTEST_ADDOPTS', 'TEMPLATE_TEST_NATIVE_IR_FILE',
                     'TEMPLATE_TEST_COPY_BODY_OP', 'TEMPLATE_TEST_DMA_NATIVE_FALLBACK_ONLY'):
            env.pop(name, None)
        for name, folder in [('TRITON_CACHE_DIR', 'cache'), ('TRITON_DUMP_DIR', 'dump'),
                             ('ASCEND_PROCESS_LOG_PATH', 'logs'), ('TMPDIR', 'tmp'),
                             ('TEMPLATE_TEST_EVIDENCE_DIR', 'evidence')]:
            path = directory / folder
            path.mkdir(mode=0o700)
            env[name] = str(path)
        env.update(TEST_OUT=str(directory), TRITON_ASCEND_COMPILE_FLOW=args.flow,
                   TRITON_ALWAYS_COMPILE='1', TRITON_DEBUG='1', PYTHONUNBUFFERED='1')
        if args.flow == 'ptoas':
            # Capture the actual compilation before finalization inlines the
            # copy helper. Keep native descriptor-proof replays unchanged.
            compiler = Path(env['TRITON_NPU_COMPILER_PATH'])
            if compiler.is_dir():
                compiler = compiler / 'bishengir-compile'
            capture = directory / 'evidence/pre-finalize.mlir'
            launcher = directory / 'compiler'
            launcher.mkdir()
            wrapper = launcher / 'bishengir-compile'
            marker = '// -----// IR Dump Before FinalizePTOASVMIBridge (finalize-ptoas-vmi-bridge) //----- //'
            wrapper.write_text(
                f'#!{sys.executable}\n'
                'import os, subprocess, sys\nfrom pathlib import Path\n'
                'bridge = os.getenv("BISHENGIR_PTOAS_BRIDGE_MODE") == "ptodsl"\n'
                f'command = [{str(compiler)!r}, *sys.argv[1:]]\n'
                'if bridge:\n'
                '    command.append("--mlir-print-ir-before=finalize-ptoas-vmi-bridge")\n'
                'result = subprocess.run(command, stderr=subprocess.PIPE)\n'
                'sys.stderr.buffer.write(result.stderr)\n'
                f'marker = {marker!r}\n'
                'text = result.stderr.decode(errors="replace")\n'
                'if bridge and result.returncode == 0 and marker in text:\n'
                '    snapshot = text.split(marker)[-1].split("// -----// IR Dump")[0]\n'
                f'    Path({str(capture)!r}).write_text(snapshot)\n'
                'raise SystemExit(result.returncode)\n')
            wrapper.chmod(0o700)
            env.update(BISHENGIR_ENABLE_PTOAS_BRIDGE='1', BISHENGIR_PTOAS_BRIDGE_MODE='ptodsl',
                       TRITON_NPU_COMPILER_PATH=str(launcher),
                       PATH=str(launcher) + os.pathsep + env.get('PATH', ''),
                       TEMPLATE_TEST_COPY_PTODSL_IR_FILE=str(capture),
                       TEMPLATE_TEST_COPY_REQUIRE_PTODSL=case[0])
            body_op = getattr(args, 'body_op', 'pto.mte_ub_l1')
            if callable(body_op):
                body_op = body_op(case)
            if body_op:
                env['TEMPLATE_TEST_COPY_BODY_OP'] = body_op
        else:
            env['BISHENGIR_ENABLE_PTOAS_BRIDGE'] = '0'
            env.pop('BISHENGIR_PTOAS_BRIDGE_MODE', None)
            env.pop('TEMPLATE_TEST_COPY_REQUIRE_PTODSL', None)
            env.pop('TEMPLATE_TEST_COPY_PTODSL_IR_FILE', None)
        if getattr(args, 'prepare_env', None):
            args.prepare_env(env, directory)
        node = getattr(args, 'node_fn', pytest_node)(args.test_file, case)
        # Profiler success alone does not prove that pytest succeeded.
        entry = directory / 'run_case.py'
        entry.write_text(
            'from pathlib import Path\nimport os\nimport sys\nimport pytest\n'
            f'status = pytest.main({[node, "-v", "--tb=short", "--junitxml=" + str(directory / "pytest.xml")]!r})\n'
            f'Path({str(directory / "pytest-exit.txt")!r}).write_text(str(int(status)))\n'
            'if os.getenv("TRITON_SIMULATOR_CLEAN_EXIT") == "1":\n'
            '    sys.stdout.flush()\n'
            '    sys.stderr.flush()\n'
            '    os._exit(int(status))\n'
            'raise SystemExit(status)\n')
        command = [args.msprof, 'op', 'simulator', '--kernel-name=*',
                   '--soc-version=Ascend950PR_9589', '--core-id=0',
                   '--output=' + str(directory / 'profile'),
                   '--application=' + shlex.join([sys.executable, str(entry)])]
        record = {'instance': case[0], 'shape': case[1], 'flow': args.flow,
                  'command': command, 'log': str(directory / 'run.log')}
        (directory / 'job.json').write_text(json.dumps(record, indent=2) + '\n')
        print(f'START {label}', flush=True)
        started = time.monotonic()
        timed_out = False
        with (directory / 'run.log').open('wb') as stream:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=directory, env=env, stdout=stream,
                stderr=asyncio.subprocess.STDOUT, start_new_session=True)
            try:
                await asyncio.wait_for(process.wait(), args.timeout)
            except asyncio.TimeoutError:
                timed_out = True
                await stop_process(process)
            except asyncio.CancelledError:
                await stop_process(process)
                raise
        status, detail = verdict(directory, process.returncode, case, args.flow, timed_out,
                                 expected_node=node.split('::')[-1])
        record.update(status=status, detail=detail, seconds=round(time.monotonic() - started, 2),
                      msprof_returncode=process.returncode)
        (directory / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
        print(f'{status} {label} ({record["seconds"]}s)' +
              (f' — {detail}; log: {record["log"]}' if status != 'PASS' else ''), flush=True)
        return record


async def run_all(cases, args, output):
    semaphore = asyncio.Semaphore(args.jobs)
    tasks = [asyncio.create_task(execute(case, i, args, output, semaphore))
             for i, case in enumerate(cases, 1)]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def main(*, test=None, catalog_fn=None, node_fn=None,
         body_op='pto.mte_ub_l1', output_family='copy-ubuf-to-cbuf', description=None,
         prepare_env=None, rank_choices=(1, 2)):
    test = test or TEST
    catalog_fn = catalog_fn or catalog
    parser = argparse.ArgumentParser(description=description or __doc__)
    parser.add_argument('--rank', type=int, choices=rank_choices, default=2)
    parser.add_argument('--instances', default='*', help='Comma-separated exact names or shell patterns')
    parser.add_argument('--shapes', help='Comma-separated case names or shell patterns')
    parser.add_argument('--jobs', '-j', type=int, default=2)
    parser.add_argument('--timeout', type=float, default=1800, help='Seconds per case')
    parser.add_argument('--flow', choices=['ptoas', 'npuir'], default='ptoas')
    parser.add_argument('--output', type=Path, help='Parent directory for a unique run directory')
    parser.add_argument('--list', '--dry-run', dest='list_only', action='store_true')
    parser.add_argument('--test-file', type=Path)
    parser.add_argument('--msprof', default='msprof')
    args = parser.parse_args()
    args.test_file = (args.test_file or test.with_name(
        test.name.replace('_2d.py', f'_{args.rank}d.py'))).resolve()
    args.node_fn = node_fn or pytest_node
    args.body_op = body_op
    args.prepare_env = prepare_env
    if args.jobs < 1 or args.timeout <= 0:
        parser.error('--jobs and --timeout must be positive')
    if any(value is not None and not patterns(value) for value in (args.instances, args.shapes)):
        parser.error('Filters cannot be empty')
    try:
        cases = select(catalog_fn(args.test_file), patterns(args.instances),
                       patterns(args.shapes) if args.shapes is not None else None)
    except (ValueError, OSError, NameError, KeyError, SyntaxError) as error:
        parser.error(str(error))
    if not cases:
        parser.error('No cases selected')
    print(f'{len(cases)} cases selected; jobs={args.jobs}', flush=True)
    if args.list_only:
        for case in cases:
            print(' '.join(case))
        return 0
    for executable in (args.msprof, os.environ.get('TRITON_NPU_COMPILER_PATH', '') + '/bishengir-compile'):
        if not shutil.which(executable):
            parser.error(f'Missing executable: {executable}; use the family shell entry point')
    if args.flow == 'ptoas' and not shutil.which(os.environ.get('TRITON_PTOAS_PATH', 'ptoas')):
        parser.error('Missing PTOAS executable')
    parent = (args.output or Path.home() / f'local-template-test-runs/{output_family}-{args.rank}d-parallel').resolve()
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y-%m-%d_%H-%M-%S_'), dir=parent))
    print(f'Output: {output}', flush=True)
    tools = {'python': sys.executable, 'compiler': os.environ.get('TRITON_NPU_COMPILER_PATH'),
             'ptoas': os.environ.get('TRITON_PTOAS_PATH')}
    (output / 'selection.json').write_text(json.dumps({'cases': cases, 'flow': args.flow, 'tools': tools}, indent=2) + '\n')
    try:
        results = asyncio.run(run_all(cases, args, output))
    except KeyboardInterrupt:
        print(f'Interrupted; completed job results remain under {output}', file=sys.stderr)
        return 130
    (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    passed = sum(result['status'] == 'PASS' for result in results)
    print(f'\nPASS {passed}/{len(results)}; FAIL {len(results) - passed}; results: {output / "results.json"}')
    return 0 if passed == len(results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
