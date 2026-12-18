"""Runner checks using a fake profiler; no compiler or simulator is launched."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_copy_ubuf_to_cbuf_2d_parallel as runner


class RunnerTests(unittest.TestCase):
    def test_catalog_and_filters(self):
        cases = runner.catalog(runner.TEST)
        self.assertEqual(len(cases), 63)
        self.assertEqual(len(runner.select(cases, ['*float'])), 13)
        self.assertEqual(len(runner.select(cases, ['*'], ['destination-*'])), 10)
        with self.assertRaises(ValueError):
            runner.select(cases, ['unknown'])

    def test_execution_and_failure_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profiler = root / 'msprof'
            profiler.write_text('''#!/usr/bin/env python3
import ast, json, os, shutil
from pathlib import Path
import shlex, sys
import xml.etree.ElementTree as ET
application = next(a.split('=', 1)[1] for a in sys.argv if a.startswith('--application='))
entry = Path(shlex.split(application)[1])
assert 'os._exit(int(status))' in entry.read_text()
assert entry.read_text().index('pytest-exit.txt') < entry.read_text().index('os._exit')
tree = ast.parse(entry.read_text())
call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and
            isinstance(n.func, ast.Attribute) and n.func.attr == 'main')
node = ast.literal_eval(call.args[0])[0]
name = node.split('::')[1]
dtype = name.split('[')[1].split('-')[0]
suffix = dict(bf16='bfloat16_t', f32='float', f16='half',
              f8e4m3='float8_e4m3_t', f8e5m2='float8_e5m2_t')[dtype]
instance = 'copy_ubuf_to_cbuf_2d_' + suffix
bridge = os.environ['TRITON_ASCEND_COMPILE_FLOW'] == 'ptoas'
assert os.environ['BISHENGIR_ENABLE_PTOAS_BRIDGE'] == ('1' if bridge else '0')
if bridge:
    assert shutil.which('bishengir-compile') == str(entry.parent / 'compiler/bishengir-compile')
    assert os.environ['TEMPLATE_TEST_COPY_REQUIRE_PTODSL'] == instance
    assert os.environ['TEMPLATE_TEST_COPY_BODY_OP'] == 'pto.mte_ub_l1'
else:
    assert 'TEMPLATE_TEST_COPY_REQUIRE_PTODSL' not in os.environ
for key in ('TRITON_CACHE_DIR', 'TRITON_DUMP_DIR', 'ASCEND_PROCESS_LOG_PATH', 'TMPDIR'):
    assert Path(os.environ[key]).parent == entry.parent
suite = ET.Element('testsuite')
ET.SubElement(suite, 'testcase', name=name)
ET.ElementTree(suite).write(entry.parent / 'pytest.xml')
(entry.parent / 'pytest-exit.txt').write_text('0')
evidence = dict(selected_symbol=('__pto_' if bridge else '') + instance,
                numerical='pass', descriptor_arguments='verified')
(Path(os.environ['TEMPLATE_TEST_EVIDENCE_DIR']) / 'pass.json').write_text(json.dumps(evidence))
print('All task success.')
''')
            profiler.chmod(0o755)
            cases = runner.catalog(runner.TEST)[::13]
            for flow in ('ptoas', 'npuir'):
                output = root / flow
                output.mkdir()
                args = argparse.Namespace(jobs=2, timeout=10, flow=flow,
                                          msprof=str(profiler), test_file=runner.TEST)
                with patch.dict(os.environ, {'TRITON_NPU_COMPILER_PATH': '/bin/true'}):
                    results = asyncio.run(runner.run_all(cases, args, output))
                self.assertEqual([r['status'] for r in results], ['PASS'] * len(cases),
                                 '\n'.join(Path(r['log']).read_text() for r in results))
                directory = Path(results[0]['log']).parent
                self.assertEqual(runner.verdict(directory, 0, cases[0], flow, True)[0], 'FAIL')
                (directory / 'pytest-exit.txt').write_text('1')
                self.assertEqual(runner.verdict(directory, 0, cases[0], flow)[0], 'FAIL')
                (directory / 'pytest-exit.txt').write_text('0')
                (directory / 'evidence/pass.json').write_text(json.dumps({
                    'selected_symbol': 'wrong', 'numerical': 'pass',
                    'descriptor_arguments': 'verified'}))
                self.assertEqual(runner.verdict(directory, 0, cases[0], flow)[0], 'FAIL')


if __name__ == '__main__':
    unittest.main()
