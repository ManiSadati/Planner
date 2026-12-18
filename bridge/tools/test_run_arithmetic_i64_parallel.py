"""Runner orchestration checks; the fake profiler never compiles a kernel."""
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

SPEC = importlib.util.spec_from_file_location(
    'i64_parallel_runner', Path(__file__).with_name('i64_parallel_utils.py'))
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def test_catalog_and_filters(self):
        namespace = runner.metadata(runner.TEST)
        cases = runner.catalog(runner.TEST)
        self.assertEqual(len(cases), len(namespace['INSTANCE_CASES']) *
                         len(namespace['SHAPE_CASES']) * len(namespace['MASK_CASES']))
        instance, shape, mask = cases[0]
        self.assertEqual(runner.select(cases, [instance], [shape], [mask]),
                         [(instance, shape, mask)])
        self.assertEqual(runner.select(cases, ['*']), cases)
        for arguments in ((['typo'], None, None),
                          ([instance], ['typo'], None),
                          ([instance], None, ['typo'])):
            with self.assertRaises(ValueError):
                runner.select(cases, *arguments)
        value = namespace['VALUE_CASES'][0].name
        self.assertEqual(runner.select_values(runner.TEST, [value]), [value])
        with self.assertRaises(ValueError):
            runner.select_values(runner.TEST, ['typo'])

    def test_family_catalogs(self):
        base = runner.TEST.parent
        expected = {'Arithmetic': ('arithmetic', 6),
                    'Conversion': ('conversion', 1), 'DMA': ('dma', 4)}
        names = set()
        for directory, (family, count) in expected.items():
            path = base / f'test_{family}_i64_native_instances.py'
            namespace = runner.metadata(path)
            self.assertEqual(len(namespace['INSTANCE_CASES']), count)
            self.assertEqual(len(runner.catalog(path)), count * 8 * 6)
            focused = runner.select(runner.catalog(path), ['*'], masks=[
                'all', 'prefix-4', 'prefix-32', 'runtime-gate'])
            self.assertEqual(len(focused), count * 8 * 4)
            current = {case.name for case in namespace['INSTANCE_CASES']}
            self.assertFalse(names & current)
            names.update(current)
        self.assertEqual(len(names), 11)

    def test_discovery_does_not_import_test(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cases.py'
            path.write_text('''raise RuntimeError("must not execute test module")
@dataclass(frozen=True)
class InstanceCase:
    name: str
@dataclass(frozen=True)
class ShapeCase:
    name: str
@dataclass(frozen=True)
class MaskCase:
    name: str
@dataclass(frozen=True)
class ValueCase:
    name: str
INSTANCE_CASES = (InstanceCase("op"),)
SHAPE_CASES = (ShapeCase("size"),)
MASK_CASES = (MaskCase("mask"),)
VALUE_CASES = (ValueCase("value"),)
''')
            self.assertEqual(runner.catalog(path), [('op', 'size', 'mask')])
            self.assertEqual(runner.select_values(path, None), ['value'])

    def test_masked_application_failures(self):
        case = ('vadd_int64_t', 'full', 'all')
        good = 'PASS instance=vadd_int64_t shape=full mask=all\nAll task success.\n'
        self.assertEqual(runner.verdict(good, 0, case)[0], 'PASS')
        for log in ('All task success.\n', good + 'Traceback (most recent call last):\n',
                    good + '[ERROR] failed\n', good * 2,
                    good.replace('mask=all', 'mask=wrong'),
                    good.replace('shape=full', 'shape=wrong')):
            self.assertEqual(runner.verdict(log, 0, case)[0], 'FAIL')
        self.assertEqual(runner.verdict(good, 1, case)[0], 'FAIL')
        self.assertEqual(runner.verdict(good, 0, case, True), ('FAIL', 'timeout'))

    def exercise(self, timeout, filter_prefix='I64_ARITH'):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profiler = root / 'fake-msprof'
            profiler.write_text('''#!/usr/bin/env python3
import json, os, time
start = time.time()
prefix = next(p for p in ('I64_ARITH', 'I64_CONVERSION', 'I64_DMA')
              if p + '_INSTANCE_FILTER' in os.environ)
time.sleep(0.3)
print(json.dumps({'start': start, 'end': time.time(),
    'prefix': prefix, 'shape': os.environ[prefix + '_SHAPE_FILTER'],
    'mask': os.environ[prefix + '_MASK_FILTER'],
    'values': os.environ[prefix + '_VALUE_FILTER'],
    'bridge': os.environ['BISHENGIR_ENABLE_PTOAS_BRIDGE'],
    'cache': os.environ['TRITON_CACHE_DIR'], 'cwd': os.getcwd()}))
print('PASS instance=' + os.environ[prefix + '_INSTANCE_FILTER'] +
      ' shape=' + os.environ[prefix + '_SHAPE_FILTER'] +
      ' mask=' + os.environ[prefix + '_MASK_FILTER'])
print('All task success.')
''')
            profiler.chmod(0o700)
            args = argparse.Namespace(msprof=str(profiler), test_file=runner.TEST,
                                      timeout=timeout, flow='ptoas', jobs=2,
                                      selected_values=['mixed-signs'], filter_prefix=filter_prefix)
            cases = [('vadd_int64_t', 'full', 'all'),
                     ('vmul_int64_t', 'tail', 'prefix')]
            with patch.dict(os.environ, {'I64_ARITH_MASK_FILTER': 'inherited-wrong',
                                         'I64_ARITH_VALUE_FILTER': 'inherited-wrong'}):
                results = asyncio.run(runner.run_all(cases, args, root))
            if timeout < 0.3:
                self.assertTrue(all(result['status'] == 'FAIL' and
                                    result['detail'] == 'timeout' for result in results))
                return
            self.assertTrue(all(result['status'] == 'PASS' for result in results),
                            [Path(result['log']).read_text() for result in results])
            logs = [json.loads(Path(result['log']).read_text().splitlines()[0])
                    for result in results]
            self.assertLess(max(log['start'] for log in logs), min(log['end'] for log in logs))
            self.assertNotEqual(logs[0]['cache'], logs[1]['cache'])
            self.assertNotEqual(logs[0]['cwd'], logs[1]['cwd'])
            self.assertEqual([log['mask'] for log in logs], ['all', 'prefix'])
            self.assertTrue(all(log['prefix'] == filter_prefix for log in logs))
            self.assertTrue(all(log['values'] == 'mixed-signs' and log['bridge'] == '1'
                                for log in logs))

    def test_concurrency_and_isolation(self):
        self.exercise(10)

    def test_conversion_filter_isolation(self):
        self.exercise(10, 'I64_CONVERSION')

    def test_dma_filter_isolation(self):
        self.exercise(10, 'I64_DMA')

    def test_timeout(self):
        self.exercise(0.05)


if __name__ == '__main__':
    unittest.main()
