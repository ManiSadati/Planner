"""Orchestration checks using a fake profiler; no kernel compilation or simulation."""
import argparse
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('fixpipe_runner', Path(__file__).with_name('run_fixpipe_parallel.py'))
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def test_catalog_and_filters(self):
        cases = runner.catalog(runner.TEST)
        self.assertEqual(runner.select(cases, ['nz2nd-f32-f32-ub'], ['small-b16']),
                         [('nz2nd-f32-f32-ub', 'shape', 'small-b16')])
        self.assertEqual(len(runner.select(cases, ['nz2nd-f32-f32-ub', 'nz2nd-dual-f32-i8-ub'], ['small-*'])), 4)
        self.assertEqual(runner.select(cases, ['*'], None), cases)
        with self.assertRaises(ValueError):
            runner.select(cases, ['not-an-instance'], None)
        with self.assertRaises(ValueError):
            runner.select(cases, ['nz2nd-f32-f32-ub'], ['not-a-shape'])

    def test_sequence_filters(self):
        cases = runner.catalog(runner.TEST)
        instance = "nz2nd-f32-f32-ub"
        self.assertEqual(runner.select(cases, [instance], None, ["enabled"]),
                         [(instance, "sequence", "enabled")])
        self.assertEqual(len(runner.select(cases, [instance], ["small-b16"], ["*"])), 3)
        with self.assertRaises(ValueError):
            runner.select(cases, [instance], None, ["unknown-sequence"])

    def test_control_filters(self):
        cases = runner.catalog(runner.TEST)
        instance = "nz2nd-f32-f32-ub"
        self.assertEqual(runner.select(cases, [instance], None, None, ["scale-half"]),
                         [(instance, "control", "scale-half")])
        self.assertEqual(len(runner.select(cases, [instance], None, None, ["*"])), 4)
        with self.assertRaises(ValueError):
            runner.select(cases, ["nz2nd-dual-f32-i8-ub"], None, None, ["*"])

    def test_masked_application_failures(self):
        case = ('nz2nd-f32-f32-ub', 'shape', 'small-b16')
        good = 'PASS instance=nz2nd-f32-f32-ub shape=13x17x9 block=16x16x16\nAll task success.\n'
        self.assertEqual(runner.verdict(good, 0, case)[0], 'PASS')
        for log in ('All task success.\n', good + 'Traceback (most recent call last):\n',
                    good * 2, good.replace('instance=nz2nd-f32-f32-ub', 'instance=nz2nd-dual-f32-i8-ub'),
                    good.replace('All task success.', ''), good + '[ERROR] simulator failure\n'):
            self.assertEqual(runner.verdict(log, 0, case)[0], 'FAIL')
        self.assertEqual(runner.verdict(good, 1, case)[0], 'FAIL')

    def exercise(self, timeout, flow):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiler = root / 'fake-msprof'
            profiler.write_text('''#!/usr/bin/env python3
import json, os, time
start = time.monotonic()
time.sleep(0.3)
print(json.dumps({'start': start, 'end': time.monotonic(),
    'shape': os.getenv('FIXPIPE_SHAPE_FILTER'),
    'flow': os.getenv('TRITON_ASCEND_COMPILE_FLOW'),
    'bridge': os.getenv('BISHENGIR_ENABLE_PTOAS_BRIDGE'),
    'mode': os.getenv('BISHENGIR_PTOAS_BRIDGE_MODE'),
    'cache': os.environ['TRITON_CACHE_DIR'], 'cwd': os.getcwd()}))
print('PASS instance=' + os.environ['FIXPIPE_INSTANCE_FILTER'] + ' shape=13x17x9 block=16x16x16')
print('All task success.')
''')
            profiler.chmod(0o700)
            args = argparse.Namespace(msprof=str(profiler), test_file=runner.TEST,
                                      timeout=timeout, flow=flow, jobs=2)
            cases = [('nz2nd-f32-f32-ub', 'shape', 'small-b16'), ('nz2nd-dual-f32-i8-ub', 'shape', 'small-b16')]
            with patch.dict(os.environ, {'FIXPIPE_INSTANCE_FILTER': 'wrong',
                                         'FIXPIPE_SHAPE_FILTER': 'wrong',
                                         'FIXPIPE_SEQUENCE_FILTER': 'wrong',
                                         'BISHENGIR_PTOAS_BRIDGE_MODE': 'inherited'}):
                results = asyncio.run(runner.run_all(cases, args, root))
            if timeout < 0.3:
                self.assertTrue(all(r['status'] == 'FAIL' and r['detail'] == 'timeout' for r in results))
                return
            self.assertTrue(all(r['status'] == 'PASS' for r in results), results)
            logs = [json.loads(Path(r['log']).read_text().splitlines()[0]) for r in results]
            self.assertLess(max(l['start'] for l in logs), min(l['end'] for l in logs))
            self.assertNotEqual(logs[0]['cache'], logs[1]['cache'])
            self.assertNotEqual(logs[0]['cwd'], logs[1]['cwd'])
            self.assertTrue(all(l['shape'] == 'small-b16' and l['flow'] == flow for l in logs))
            self.assertTrue(all(l['bridge'] == ('1' if flow == 'ptoas' else '0') for l in logs))
            self.assertTrue(all(l['mode'] == ('ptodsl' if flow == 'ptoas' else None) for l in logs))
            self.assertTrue(all(Path(r['log']).parent.joinpath('result.json').is_file() for r in results))

    def test_ptoas_concurrency_and_isolation(self):
        self.exercise(10, 'ptoas')

    def test_npuir_concurrency_and_isolation(self):
        self.exercise(10, 'npuir')

    def test_timeout(self):
        self.exercise(0.05, 'ptoas')


if __name__ == '__main__':
    unittest.main()
