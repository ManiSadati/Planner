"""Orchestration checks; the fake profiler never compiles or simulates a kernel."""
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

SPEC = importlib.util.spec_from_file_location('mmadl1_runner', Path(__file__).with_name('run_mmadl1_parallel.py'))
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def test_catalog_and_filters(self):
        cases = runner.catalog(runner.TEST)
        selected = runner.select(cases, ['f16-nn'], None, ['*'])
        self.assertEqual(len(selected), 5)
        self.assertEqual(runner.select(cases, ['f16-nn'], ['small-b16'], None),
                         [('f16-nn', 'shape', 'small-b16')])
        self.assertEqual(len(runner.select(cases, ['f16-nn'], ['small-b16'], ['enabled'])), 2)
        with self.assertRaises(ValueError):
            runner.select(cases, ['f16-nn'], None, ['typo'])

    def test_masked_application_failures(self):
        case = ('f16-nn', 'sequence', 'enabled')
        good = 'PASS instance=f16-nn case=nn-single x=1\nAll task success.\n'
        self.assertEqual(runner.verdict(good, 0, case)[0], 'PASS')
        for log in ('All task success.\n', good + 'Traceback (most recent call last):\n', good * 2):
            self.assertEqual(runner.verdict(log, 0, case)[0], 'FAIL')
        self.assertEqual(runner.verdict(good, 1, case)[0], 'FAIL')

    def exercise(self, timeout):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profiler = root / 'fake-msprof'
            profiler.write_text('''#!/usr/bin/env python3
import json, os, time
start = time.time()
time.sleep(0.3)
print(json.dumps({'start': start, 'end': time.time(),
    'shape': os.getenv('MMADL1_SHAPE_FILTER'),
    'sequence': os.getenv('MMADL1_SEQUENCE_FILTER'),
    'cache': os.environ['TRITON_CACHE_DIR'], 'cwd': os.getcwd()}))
print('PASS instance=' + os.environ['MMADL1_INSTANCE_FILTER'] + ' shape=13x17x9 block=16x16x16')
print('All task success.')
''')
            profiler.chmod(0o700)
            args = argparse.Namespace(msprof=str(profiler), test_file=runner.TEST,
                                      timeout=timeout, flow='ptoas', jobs=2)
            cases = [('f16-nn', 'shape', 'small-b16'), ('bf16-nn', 'shape', 'small-b16')]
            with patch.dict(os.environ, {'MMADL1_SEQUENCE_FILTER': 'inherited-wrong-filter'}):
                results = asyncio.run(runner.run_all(cases, args, root))
            if timeout < 0.3:
                self.assertTrue(all(r['status'] == 'FAIL' and r['detail'] == 'timeout' for r in results))
                return
            self.assertTrue(all(r['status'] == 'PASS' for r in results),
                            [Path(r['log']).read_text() for r in results])
            logs = [json.loads(Path(r['log']).read_text().splitlines()[0]) for r in results]
            self.assertLess(max(l['start'] for l in logs), min(l['end'] for l in logs))
            self.assertNotEqual(logs[0]['cache'], logs[1]['cache'])
            self.assertNotEqual(logs[0]['cwd'], logs[1]['cwd'])
            self.assertTrue(all(l['sequence'] is None and l['shape'] == 'small-b16' for l in logs))

    def test_concurrency_and_isolation(self):
        self.exercise(10)

    def test_timeout(self):
        self.exercise(0.05)


if __name__ == '__main__':
    unittest.main()
