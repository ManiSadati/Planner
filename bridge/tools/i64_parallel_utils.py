#!/usr/bin/env python3
"""Run I64 family script cases in independent msprof simulators.

Use the family shell entry point to configure the local simulator toolchain.
Catalog discovery evaluates only the test's metadata definitions, not its
Torch imports, JIT kernels, assertions, or execution entry point.
"""
import argparse
import ast
import asyncio
from dataclasses import dataclass
from datetime import datetime
import fnmatch
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import sys
import tempfile
import time

ROOT = Path(os.environ.get("ASCEND_NPU_IR_ROOT", str(Path.home() / "AscendNPU-IR"))).expanduser().resolve()
TEST = ROOT / 'bishengir/test/Integration/PTOASBridge/template_runtime/a5/Vector/I64/test_arithmetic_i64_native_instances.py'


def metadata(path):
    """Read case declarations without importing Torch, Triton, or the test."""
    sources = [path]
    shared = path.parent / 'i64_runtime_utils.py'
    if shared.is_file():
        sources.insert(0, shared)
    tree = ast.Module(body=[node for source in sources
                           for node in ast.parse(source.read_text(), filename=str(source)).body],
                      type_ignores=[])
    classes = {'InstanceCase', 'ShapeCase', 'MaskCase', 'ValueCase'}
    tables = {'INSTANCE_CASES', 'SHAPE_CASES', 'MASK_CASES', 'VALUE_CASES',
              'INSTANCE_CASE_FILTERS', 'EXTRA_SHAPE_CASES', 'EXTRA_MASK_CASES'}
    definitions = [node for node in tree.body if (
        isinstance(node, ast.ClassDef) and node.name in classes
    ) or (
        isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in tables
            for target in node.targets)
    )]
    namespace = {'dataclass': dataclass, '__name__': __name__}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def catalog(path):
    cases = metadata(path)
    filters = cases.get('INSTANCE_CASE_FILTERS', {})
    default_shapes = cases['SHAPE_CASES']
    all_shapes = default_shapes + cases.get('EXTRA_SHAPE_CASES', ())
    default_masks = cases['MASK_CASES']
    all_masks = default_masks + cases.get('EXTRA_MASK_CASES', ())
    return [(instance.name, shape.name, mask.name)
            for instance in cases['INSTANCE_CASES']
            for shape in (all_shapes if instance.name in filters else default_shapes)
            for mask in (all_masks if instance.name in filters else default_masks)
            if (shape.name, mask.name) in filters.get(instance.name, ((shape.name, mask.name),))]


def patterns(value):
    return [part.strip() for part in value.split(',') if part.strip()]


def select(cases, instances, shapes=None, masks=None):
    selected = list(cases)
    for index, label, choices in ((0, 'instance', instances),
                                  (1, 'shape', shapes), (2, 'mask', masks)):
        if choices is None:
            continue
        for pattern in choices:
            if not any(fnmatch.fnmatchcase(case[index], pattern) for case in selected):
                raise ValueError(f'Unknown selected {label}/pattern: {pattern}')
        selected = [case for case in selected if any(
            fnmatch.fnmatchcase(case[index], pattern) for pattern in choices)]
    return selected


def select_values(path, choices):
    names = [case.name for case in metadata(path)['VALUE_CASES']]
    if choices is None:
        return names
    for pattern in choices:
        if not any(fnmatch.fnmatchcase(name, pattern) for name in names):
            raise ValueError(f'Unknown value/pattern: {pattern}')
    return [name for name in names if any(fnmatch.fnmatchcase(name, pattern)
                                        for pattern in choices)]


def verdict(log, returncode, case, timed_out=False):
    passed = [line for line in log.splitlines() if line.startswith('PASS ')]
    if timed_out:
        return 'FAIL', 'timeout'
    if returncode != 0:
        return 'FAIL', f'msprof exit {returncode}'
    if re.search(r'Traceback \(most recent call last\)|\[ERROR\]|Running task failed|Child process exited', log):
        return 'FAIL', 'application or simulator error in log'
    if len(passed) != 1 or not all(token in passed[0].split() for token in (
        f'instance={case[0]}', f'shape={case[1]}', f'mask={case[2]}')):
        return 'FAIL', f'expected exactly one matching PASS, found {len(passed)}'
    if 'All task success.' not in log:
        return 'FAIL', 'profiler did not report successful completion'
    return 'PASS', passed[0]


async def stop_process(process):
    # Stop the complete simulator/application group, including on Ctrl-C.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        await asyncio.wait_for(process.wait(), 10)
    except asyncio.TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()


async def execute(case, index, args, output, semaphore):
    async with semaphore:
        label = '-'.join(case)
        directory = output / f'{index:04d}-{label}'
        directory.mkdir(mode=0o700)
        env = os.environ.copy()
        for prefix in ('I64_ARITH', 'I64_CONVERSION', 'I64_DMA', 'I64_REDUCTION'):
            for suffix in ('INSTANCE', 'SHAPE', 'MASK', 'VALUE'):
                env.pop(f'{prefix}_{suffix}_FILTER', None)
        for name in ('PYTEST_ADDOPTS', 'TEMPLATE_TEST_EVIDENCE_DIR'):
            env.pop(name, None)
        prefix = getattr(args, 'filter_prefix', 'I64_ARITH')
        env[prefix + '_INSTANCE_FILTER'] = case[0]
        env[prefix + '_SHAPE_FILTER'] = case[1]
        env[prefix + '_MASK_FILTER'] = case[2]
        env[prefix + '_VALUE_FILTER'] = ','.join(args.selected_values)
        env['TEMPLATE_TEST_EVIDENCE_DIR'] = str(directory / 'evidence')
        for name, folder in [('TRITON_CACHE_DIR', 'cache'), ('TRITON_DUMP_DIR', 'dump'),
                             ('ASCEND_PROCESS_LOG_PATH', 'logs'), ('TMPDIR', 'tmp')]:
            path = directory / folder
            path.mkdir(mode=0o700)
            env[name] = str(path)
        env.update(TEST_OUT=str(directory), TRITON_ASCEND_COMPILE_FLOW=args.flow,
                   TRITON_ALWAYS_COMPILE='1', TRITON_DEBUG='1', PYTHONUNBUFFERED='1')
        if args.flow == 'ptoas':
            env.update(BISHENGIR_ENABLE_PTOAS_BRIDGE='1', BISHENGIR_PTOAS_BRIDGE_MODE='ptodsl')
        else:
            env['BISHENGIR_ENABLE_PTOAS_BRIDGE'] = '0'
            env.pop('BISHENGIR_PTOAS_BRIDGE_MODE', None)
        command = [args.msprof, 'op', 'simulator', '--kernel-name=*',
                   '--soc-version=Ascend950PR_9589', '--core-id=0',
                   '--output=' + str(directory / 'profile'),
                   '--application=' + shlex.join([sys.executable, str(args.test_file)])]
        record = {'instance': case[0], 'shape': case[1], 'mask': case[2],
                  'values': args.selected_values,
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
        text = (directory / 'run.log').read_text(errors='replace')
        status, detail = verdict(text, process.returncode, case, timed_out)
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


def main(test_file=TEST, family='arithmetic', filter_prefix='I64_ARITH'):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instances', default='*', help='Comma-separated names or shell patterns (default: all)')
    parser.add_argument('--shapes', help='Comma-separated shape names/patterns')
    parser.add_argument('--masks',
                        help='Comma-separated mask names/patterns (default: all,prefix-4,prefix-32,runtime-gate)')
    parser.add_argument('--values', help='Comma-separated value-case names/patterns (default: all per job)')
    parser.add_argument('--jobs', '-j', type=int, default=2, help='Concurrent simulators (default: 2)')
    parser.add_argument('--timeout', type=float, default=1800, help='Seconds per case (default: 1800)')
    parser.add_argument('--flow', choices=['ptoas', 'npuir'], default='ptoas')
    parser.add_argument('--output', type=Path, help='Parent directory for a unique run directory')
    parser.add_argument('--list', '--dry-run', dest='list_only', action='store_true', help='List selected cases without running')
    parser.add_argument('--test-file', type=Path, default=test_file)
    parser.add_argument('--msprof', default='msprof')
    args = parser.parse_args()
    args.test_file = args.test_file.resolve()
    args.filter_prefix = filter_prefix
    if args.jobs < 1 or args.timeout <= 0:
        parser.error('--jobs and --timeout must be positive')
    if any(value is not None and not patterns(value) for value in [args.instances, args.shapes, args.masks, args.values]):
        parser.error('Filters cannot be empty; omit a filter to leave it unspecified')
    try:
        cases = select(catalog(args.test_file), patterns(args.instances),
                       patterns(args.shapes) if args.shapes is not None else None,
                       patterns(args.masks) if args.masks is not None else None)
        if args.masks is None:
            default_masks = {"all", "prefix-4", "prefix-32", "runtime-gate"}
            default_masks.update(mask.name for mask in
                                 metadata(args.test_file).get("EXTRA_MASK_CASES", ()))
            cases = [case for case in cases if case[2] in default_masks]
        args.selected_values = select_values(
            args.test_file, patterns(args.values) if args.values is not None else None)
    except (ValueError, OSError, NameError, KeyError, SyntaxError) as error:
        parser.error(str(error))
    if not cases:
        parser.error('No cases selected')
    print(f'{len(cases)} cases selected; jobs={args.jobs}', flush=True)
    if args.list_only:
        for case in cases:
            print(' '.join(case) + ' values=' + ','.join(args.selected_values))
        return 0
    for executable in [args.msprof, os.environ.get('TRITON_NPU_COMPILER_PATH', '') + '/bishengir-compile']:
        if not shutil.which(executable):
            parser.error(f'Missing executable: {executable}; use run_{family}_i64_parallel.sh')
    if args.flow == 'ptoas' and not shutil.which(os.environ.get('TRITON_PTOAS_PATH', 'ptoas')):
        parser.error('Missing PTOAS executable')
    parent = (args.output or Path.home() / f'local-template-test-runs/{family}-i64-parallel').resolve()
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y-%m-%d_%H-%M-%S_'), dir=parent))
    print(f'Output: {output}', flush=True)
    tools = {'python': sys.executable, 'compiler': os.environ.get('TRITON_NPU_COMPILER_PATH'),
             'ptoas': os.environ.get('TRITON_PTOAS_PATH')}
    (output / 'selection.json').write_text(json.dumps({'cases': cases, 'values': args.selected_values, 'tools': tools}, indent=2) + '\n')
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
    sys.exit(main())
