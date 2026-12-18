#!/usr/bin/env python3
"""Run I64 conversion runtime cases with the shared simulator runner."""
from i64_parallel_utils import (
    ROOT, catalog, metadata, patterns, run_all, select, select_values, verdict,
)
from i64_parallel_utils import main as _main

TEST = ROOT / 'bishengir/test/Integration/PTOASBridge/template_runtime/a5/Vector/I64/test_conversion_i64_native_instances.py'


def main():
    return _main(TEST, 'conversion', 'I64_CONVERSION')


if __name__ == '__main__':
    raise SystemExit(main())
