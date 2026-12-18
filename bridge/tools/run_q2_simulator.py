#!/usr/bin/env python3
"""Small Q2 solve-tril correctness check, or one original pytest node on CANN."""
from __future__ import annotations

import argparse
import ast
import fnmatch
import os
import sys
import traceback
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cce", "ptodsl"), default="cce")
    parser.add_argument("--kernel", choices=("solve_tril", "solve_tril_mxr"), default="solve_tril")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--heads", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, choices=(16, 32, 64), default=64)
    parser.add_argument("--pytest-node", help="Exact Q2 pytest node ID; replaces the small correctness check")
    parser.add_argument("--pattern", action="append", help="Glob for original Q2 pytest node IDs, e.g. '*test_solve_tril*'")
    parser.add_argument("--max-cases", "--limit", type=int, default=1, help="Maximum cases to run (default: 1; 0: all matches)")
    parser.add_argument("--list-tests", "--dry-run", action="store_true", help="List selected tests without running kernels")
    parser.add_argument("--small-config", action="store_true", help="Run one reduced correctness adapter per matching fla_perf solve-tril function")
    args = parser.parse_args()
    if args.max_cases < 0 or (args.pytest_node and args.pattern):
        parser.error("max-cases must be nonnegative; use either pytest-node or pattern")
    if args.list_tests and not (args.pytest_node or args.pattern):
        parser.error("list-tests requires pytest-node or pattern")
    if args.small_config and (not args.pattern or args.pytest_node):
        parser.error("small-config requires pattern and does not accept pytest-node")
    if min(args.batch, args.tokens, args.heads) < 1 or args.tokens % args.chunk_size:
        parser.error("batch/heads/tokens must be positive; tokens must be divisible by chunk-size")
    if args.backend == "ptodsl":
        os.environ["BISHENGIR_ENABLE_PTOAS_BRIDGE"] = "1"
        os.environ["BISHENGIR_PTOAS_BRIDGE_MODE"] = "ptodsl"
    else:
        os.environ.pop("BISHENGIR_ENABLE_PTOAS_BRIDGE", None)
        os.environ.pop("BISHENGIR_PTOAS_BRIDGE_MODE", None)

    if args.small_config:
        root = Path(os.environ["Q2_ROOT"])
        supported = {
            "test_solve_tril_perf": ("solve_tril", False),
            "test_solve_tril_varlen_perf": ("solve_tril", True),
            "test_solve_tril_mxr_perf": ("solve_tril_mxr", False),
            "test_solve_tril_mxr_varlen_perf": ("solve_tril_mxr", True),
        }
        cases = []
        for path in sorted((root / "tests/fla_perf").glob("*test_solve_tril*.py")):
            for node in ast.parse(path.read_text()).body:
                if not isinstance(node, ast.FunctionDef) or node.name not in supported:
                    continue
                nodeid = f"{path.relative_to(root)}::{node.name}"
                if any(fnmatch.fnmatchcase(nodeid, pattern) for pattern in args.pattern):
                    cases.append((nodeid, *supported[node.name]))
        if args.max_cases:
            cases = cases[:args.max_cases]
        if not cases:
            parser.error("pattern matched no supported small-config solve-tril functions")
        if args.batch != 1 and any(varlen for _, _, varlen in cases):
            parser.error("small-config varlen checks require batch=1")
        print(f"Backend: {args.backend}; reduced correctness adapters (original pytest bodies are not run)", flush=True)
        failures = 0
        for nodeid, kernel, varlen in cases:
            print(f"{nodeid}: B={args.batch}, T={args.tokens}, H={args.heads}, BT={args.chunk_size}, varlen={varlen}", flush=True)
            if not args.list_tests:
                try:
                    run_small_check(args, kernel, varlen)
                except Exception:
                    failures += 1
                    traceback.print_exc()
        return int(failures != 0)

    import torch
    import torch_npu  # registers the simulated NPU with torch

    print(f"Backend: {args.backend}", flush=True)
    if args.pytest_node or args.pattern:
        import pytest

        class SingleLaunch:
            def pytest_collection_modifyitems(self, config, items):
                if not args.pattern:
                    return
                selected, deselected = [], []
                for item in items:
                    matches = any(fnmatch.fnmatchcase(item.nodeid, pattern) for pattern in args.pattern)
                    if matches and (args.list_tests or not args.max_cases or len(selected) < args.max_cases):
                        selected.append(item)
                    else:
                        deselected.append(item)
                config.hook.pytest_deselected(items=deselected)
                items[:] = selected

            def pytest_runtest_setup(self, item):
                # Hardware profiling is unsuitable for operator simulation.
                if hasattr(item.module, "profiling_test"):
                    def launch_once(fn_triton, device_type, device):
                        fn_triton()
                        torch.npu.synchronize()
                        print("Simulator single launch completed (performance test has no numerical assertion)")
                    item.module.profiling_test = launch_once

        root = Path(os.environ["Q2_ROOT"])
        os.chdir(root)
        # Restrict collection by file before matching full node IDs. Avoid
        # importing unrelated suites and their optional hardware dependencies.
        paths = [args.pytest_node] if args.pytest_node else [
            str(path.relative_to(root)) for path in sorted((root / "tests").rglob("test_*.py"))
            if any(fnmatch.fnmatchcase(str(path.relative_to(root)), pattern.split("::")[0])
                   or fnmatch.fnmatchcase(path.stem, pattern.split("::")[0])
                   for pattern in args.pattern)
        ]
        if not paths:
            parser.error("pattern matched no Q2 test files; include the test filename in the glob")
        options = ["-sv", "--rootdir", str(root), *paths]
        if args.list_tests:
            options.append("--collect-only")
        return int(pytest.main(options, plugins=[SingleLaunch()]))

    return run_small_check(args, args.kernel)


def run_small_check(args, kernel, varlen=False) -> int:
    import torch
    import torch_npu
    from importlib import import_module
    solve = getattr(import_module(f"fla.ops.utils.{kernel}"), kernel)
    torch.manual_seed(0)
    b, t, h, bt = args.batch, args.tokens, args.heads, args.chunk_size
    # Match Q2's stable input construction, doing setup and reference on CPU.
    # Keep BT=64 by default: BT=16 takes a different path without the same dots.
    k = torch.nn.functional.normalize(torch.randn(b, h, t // bt, bt, 64), dim=-1)
    a = (k @ k.transpose(-1, -2)).tril(-1)
    ref = torch.linalg.inv(a + torch.eye(bt)).reshape(b, h, t, bt).transpose(1, 2).contiguous()
    a = a.reshape(b, h, t, bt).transpose(1, 2).contiguous().to("npu")
    print(f"Q2 {kernel}: B={b}, T={t}, H={h}, BT={bt}, FP32/IEEE, varlen={varlen}", flush=True)
    os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "1"
    kwargs = {}
    if varlen:
        # One short aligned sequence; exercise the varlen kernel branch while
        # avoiding GPU-side chunk-index preparation and large helper kernels.
        kwargs["cu_seqlens"] = torch.tensor([0, t], dtype=torch.int32).to("npu")
        kwargs["chunk_indices"] = torch.tensor([[0, i] for i in range(t // bt)], dtype=torch.int64).to("npu")
    result = solve(a, **kwargs)
    torch.npu.synchronize()
    result = result.cpu()
    # Same error-ratio criterion used by Q2's assert_close, with an absolute floor.
    max_error = (result - ref).abs().max().item()
    ratio = ((result - ref).square().mean().sqrt() / (ref.square().mean().sqrt() + 1e-8)).item()
    print(f"max error: {max_error}; RMS error ratio: {ratio}", flush=True)
    if not torch.isfinite(result).all() or (max_error > 1e-6 and ratio > 1e-4):
        raise AssertionError("Q2 solve-tril correctness check failed")
    print("PASS: Q2 kernel agrees with CPU inverse", flush=True)
    return 0


if __name__ == "__main__":
    status = 1
    try:
        status = main()
    except Exception:
        traceback.print_exc()
    # The installed TorchNPU can segfault on simulator interpreter teardown.
    # Flush diagnostics and preserve the test status before that teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    if os.environ.get("OUT"):
        Path(os.environ["OUT"], "test-exit-code").write_text(str(status))
    os._exit(status)
