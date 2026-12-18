#!/usr/bin/env python3
"""Run unchanged Fixpipe script cases in independent msprof simulators.

Use run_fixpipe_parallel.sh to configure the local simulator toolchain.
Catalog discovery evaluates only the test's metadata definitions, not its
Torch imports, JIT kernels, assertions, or execution entry point.
"""
import argparse
import ast
import asyncio
import csv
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
TEST = ROOT / 'bishengir/test/Integration/PTOASBridge/template_runtime/a5/Cube/Fixpipe/native-instances/test_fixpipe_native_instances.py'


class DTypeNames:
    def __getattr__(self, name):
        return name


def catalog(path):
    tree = ast.parse(path.read_text(), filename=str(path))
    definitions = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in ('InstanceCase', 'ShapeCase', 'SequenceCase', 'ControlCase'):
            definitions.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and
            (t.id.endswith(('_SHAPE_CASES', '_SEQUENCE_CASES', '_CONTROL_CASES')) or t.id in ('INSTANCE_CASES', 'SHAPE_CASES'))
            for t in node.targets
        ):
            definitions.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in ('shape_cases_for', 'sequence_cases_for', 'control_cases_for'):
            definitions.append(node)
    namespace = {'dataclass': dataclass, 'torch': DTypeNames(), '__name__': __name__}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), 'exec'), namespace)
    return [(instance.name, kind, case.name)
            for instance in namespace['INSTANCE_CASES']
            for kind, selector in [('shape', 'shape_cases_for'), ('sequence', 'sequence_cases_for'), ('control', 'control_cases_for')]
            for case in namespace[selector](instance)]


def patterns(value):
    return [part.strip() for part in value.split(',') if part.strip()]


def select(cases, instances, shapes, sequences=None, controls=None):
    def matches(name, choices):
        return any(fnmatch.fnmatchcase(name, choice) for choice in choices)
    for pattern in instances:
        if not any(fnmatch.fnmatchcase(c[0], pattern) for c in cases):
            raise ValueError(f'Unknown instance/pattern: {pattern}')
    cases = [c for c in cases if matches(c[0], instances)]
    for kind, choices in [('shape', shapes), ('sequence', sequences), ('control', controls)]:
        for pattern in choices or []:
            if not any(c[1] == kind and fnmatch.fnmatchcase(c[2], pattern) for c in cases):
                raise ValueError(f'No selected instance supports {kind}: {pattern}')
    filtered = shapes is not None or sequences is not None or controls is not None
    return [c for c in cases if not filtered or (
        c[1] == 'shape' and shapes is not None and matches(c[2], shapes)
    ) or (c[1] == 'sequence' and sequences is not None and matches(c[2], sequences)) or (
        c[1] == 'control' and controls is not None and matches(c[2], controls))]


def verify_dual_trace(directory, pass_line):
    mode_match = re.search(r"\bdual_mode=([12])\b", pass_line)
    path_match = re.search(r"\bdual_path=(hardware|software)\b", pass_line)
    if not mode_match or not path_match:
        raise AssertionError("dual testcase did not report its expected mode/path")
    mode = int(mode_match[1])
    hardware = path_match[1] == "hardware"
    evidence = []
    files = sorted(Path(directory).glob("profile/*/simulator/core*.cubecore*/*instr_exe.csv"))
    if not files:
        raise AssertionError("missing cube instruction CSV; cannot verify executed dual path")
    for file in files:
        transfers = []
        with file.open() as stream:
            for row in csv.DictReader(stream):
                if row["instr"] != "FIX_L0C_TO_DST" or "Dst:UB," not in row["detail"]:
                    continue
                match = re.search(r"XT:X\d+=(0x[0-9a-fA-F]+|0)(?:,|$)", row["detail"])
                if not match:
                    raise AssertionError(f"missing XT control value: {row}")
                control = int(match[1], 0)
                transfers.append({"pc": row["addr"], "count": int(row["call_count"]),
                                  "dual_mode": (control >> 16) & 3,
                                  "subblock": (control >> 18) & 1,
                                  "control": hex(control)})
        if not transfers:
            continue
        if hardware:
            assert all(t["dual_mode"] == mode for t in transfers), transfers
        else:
            assert all(t["dual_mode"] == 0 for t in transfers), transfers
            counts = [sum(t["count"] for t in transfers if t["subblock"] == i)
                      for i in (0, 1)]
            assert counts[0] > 0 and counts[0] == counts[1], counts
        evidence.append({"file": str(file), "transfers": transfers})
    if not evidence:
        raise AssertionError("no executed L0C-to-UB transfers found")
    return {"expected_mode": mode, "expected_path": path_match[1], "evidence": evidence}


def verdict(log, returncode, case, timed_out=False):
    passed = [line for line in log.splitlines() if line.startswith('PASS ')]
    if timed_out:
        return 'FAIL', 'timeout'
    if returncode != 0:
        return 'FAIL', f'msprof exit {returncode}'
    if re.search(r'Traceback \(most recent call last\)|\[ERROR\]|Running task failed|Child process exited', log):
        return 'FAIL', 'application or simulator error in log'
    if len(passed) != 1 or f'instance={case[0]} ' not in passed[0]:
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
        for name in ('FIXPIPE_INSTANCE_FILTER', 'FIXPIPE_SHAPE_FILTER', 'FIXPIPE_SEQUENCE_FILTER', 'FIXPIPE_CONTROL_FILTER',
                     'PYTEST_ADDOPTS', 'TEMPLATE_TEST_EVIDENCE_DIR'):
            env.pop(name, None)
        env['FIXPIPE_INSTANCE_FILTER'] = case[0]
        env['FIXPIPE_' + case[1].upper() + '_FILTER'] = case[2]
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
        record = {'instance': case[0], 'kind': case[1], 'case': case[2],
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
        if status == 'PASS' and case[0] in ('nz2nd-dual-f32-f32-ub', 'nz2nd-dual-i32-i32-ub', 'nz2dn-dual-f32-f32-ub'):
            try:
                pass_line = next(line for line in text.splitlines() if line.startswith('PASS '))
                trace = verify_dual_trace(directory, pass_line)
                record['dual_trace'] = trace
                (directory / 'dual-trace.json').write_text(json.dumps(trace, indent=2) + '\n')
                detail += ' [executed dual path verified]'
            except (AssertionError, KeyError, ValueError, OSError, StopIteration) as error:
                status, detail = 'FAIL', 'dual instruction assertion: ' + str(error)
        record.update(status=status, detail=detail, seconds=round(time.monotonic() - started, 2),
                      msprof_returncode=process.returncode)
        (directory / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
        print(f'{status} {label} ({record["seconds"]}s)' +
              (f' — {detail}; log: {record["log"]}' if status != 'PASS' else
               (' [executed dual path verified]' if 'dual_trace' in record else '')), flush=True)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instances', default='*', help='Comma-separated names or shell patterns (default: all)')
    parser.add_argument('--shapes', help='Comma-separated shape names/patterns')
    parser.add_argument('--sequences', help='Comma-separated sequence names/patterns; may be combined with --shapes')
    parser.add_argument('--controls', help='Comma-separated control names/patterns')
    parser.add_argument('--jobs', '-j', type=int, default=2, help='Concurrent simulators (default: 2)')
    parser.add_argument('--timeout', type=float, default=1800, help='Seconds per case (default: 1800)')
    parser.add_argument('--flow', choices=['ptoas', 'npuir'], default='ptoas')
    parser.add_argument('--output', type=Path, help='Parent directory for a unique run directory')
    parser.add_argument('--list', '--dry-run', dest='list_only', action='store_true', help='List selected cases without running')
    parser.add_argument('--test-file', type=Path, default=TEST)
    parser.add_argument('--msprof', default='msprof')
    args = parser.parse_args()
    args.test_file = args.test_file.resolve()
    if args.jobs < 1 or args.timeout <= 0:
        parser.error('--jobs and --timeout must be positive')
    if any(value is not None and not patterns(value) for value in [args.shapes, args.sequences, args.controls]):
        parser.error('Filters cannot be empty; omit a filter to leave it unspecified')
    try:
        cases = select(catalog(args.test_file), patterns(args.instances),
                       patterns(args.shapes) if args.shapes is not None else None,
                       patterns(args.sequences) if args.sequences is not None else None,
                       patterns(args.controls) if args.controls is not None else None)
    except (ValueError, OSError, NameError) as error:
        parser.error(str(error))
    if not cases:
        parser.error('No cases selected')
    print(f'{len(cases)} cases selected; jobs={args.jobs}', flush=True)
    if args.list_only:
        for case in cases:
            print(' '.join(case))
        return 0
    for executable in [args.msprof, os.environ.get('TRITON_NPU_COMPILER_PATH', '') + '/bishengir-compile']:
        if not shutil.which(executable):
            parser.error(f'Missing executable: {executable}; use run_fixpipe_parallel.sh')
    if args.flow == 'ptoas' and not shutil.which(os.environ.get('TRITON_PTOAS_PATH', 'ptoas')):
        parser.error('Missing PTOAS executable')
    parent = (args.output or Path.home() / 'local-template-test-runs/fixpipe-parallel').resolve()
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y-%m-%d_%H-%M-%S_'), dir=parent))
    print(f'Output: {output}', flush=True)
    tools = {'python': sys.executable, 'compiler': os.environ.get('TRITON_NPU_COMPILER_PATH'),
             'ptoas': os.environ.get('TRITON_PTOAS_PATH')}
    (output / 'selection.json').write_text(json.dumps({'cases': cases, 'tools': tools}, indent=2) + '\n')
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
