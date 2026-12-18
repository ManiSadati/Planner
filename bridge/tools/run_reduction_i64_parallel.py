#!/usr/bin/env python3
"""Run I64 reduction runtime cases with the shared simulator runner."""
from i64_parallel_utils import ROOT, main

TEST = ROOT / "bishengir/test/Integration/PTOASBridge/template_runtime/a5/Vector/I64/test_reduction_i64_native_instances.py"

if __name__ == "__main__":
    raise SystemExit(main(TEST, "reduction", "I64_REDUCTION"))
