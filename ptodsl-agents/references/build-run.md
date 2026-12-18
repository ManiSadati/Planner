# Build, generation and test commands

These are recipes for implementation assignments, not commands to execute for
a status-only request. Resolve actual roots and check installed tools first.
Each role may use these recipes. One assigned owner controls a build/install
prefix at a time; record it in the task before running a shared build.

## Baseline and build

```bash
export PLANNER_ROOT="${PLANNER_ROOT:-$HOME/Planner}"
export ASCEND_NPU_IR_ROOT="${ASCEND_NPU_IR_ROOT:-$HOME/AscendNPU-IR}"
export NPUIR_BUILD="${NPUIR_BUILD:-$ASCEND_NPU_IR_ROOT/build}"
export PTOAS_BUILD="${PTOAS_BUILD:-$ASCEND_NPU_IR_ROOT/build-ptoas}"
export CUBE="$ASCEND_NPU_IR_ROOT/bishengir/lib/Template/lib/RegBase/Cube"
export INST="$CUBE/PTODSL/instantiations"
export CONVERSION_TESTS="$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion"
export RUNTIME="$ASCEND_NPU_IR_ROOT/bishengir/test/Integration/PTOASBridge/template_runtime"
export MMAD_RUNTIME="$RUNTIME/a5/Cube/MmadL1/native-instances/test_mmadl1_native_instances.py"
export ND_RUNTIME="$RUNTIME/a5/Cube/Nd2Nz/native-instances/test_nd2nz_native_instances.py"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
umask 077
export PTODSL_RUN_DIR="$(mktemp -d /tmp/ptodsl-team.XXXXXX)"
git -C "$ASCEND_NPU_IR_ROOT" status --short
git -C "$ASCEND_NPU_IR_ROOT" diff --stat
git -C "$ASCEND_NPU_IR_ROOT" diff --cached --stat
git -C "$ASCEND_NPU_IR_ROOT" rev-parse HEAD
git -C "$ASCEND_NPU_IR_ROOT" submodule status
rg 'CMAKE_HOME_DIRECTORY:|CMAKE_INSTALL_PREFIX:' "$NPUIR_BUILD/CMakeCache.txt"
```

Read relevant staged/unstaged diffs before touching code. Record NPU-IR, Ascend
LLVM (`third-party/llvm-project`), PTOAS, PTO LLVM revisions and dirty scope.
Do not switch branches, stash user edits, or recreate the configured build to
obtain a cleaner baseline.

```bash
cmake --build "$NPUIR_BUILD" --target bishengir-opt bishengir-compile -j2
```

Changing registered resources can trigger CMake regeneration and a registry
recompile. If explicit regeneration is needed, read `CMAKE_HOME_DIRECTORY` and
reuse that exact existing configuration. Do not assume a root `CMakeLists.txt`
or reconfigure LLVM options. Rebuild PTOAS only if required frontend/bindings
or backend changes make it necessary; new supported instances alone do not.

Runtime often uses `build/install/bin`, while lit uses `build/bin`. Refresh the
products component if the assigned tests use the installed prefix:

```bash
cmake --install "$NPUIR_BUILD" --component bishengir-publish-products
# Substitute the target resource name in both commands.
cmp "$INST/mmadl1_f16_f32_nn.mlir" "$NPUIR_BUILD/lib/bishengir/ptodsl/cube/mmadl1_f16_f32_nn.mlir"
cmp "$INST/mmadl1_f16_f32_nn.mlir" "$NPUIR_BUILD/install/lib/bishengir/ptodsl/cube/mmadl1_f16_f32_nn.mlir"
```

Verify the actual compiler resolved by tests and its executable-relative
`../lib/bishengir/ptodsl/{cube,vector}` resources. A stale installed binary or
compiled registry can invalidate an otherwise fresh source-resource comparison.
Known local ccache temporary-file permissions and simulator sockets may need
session escalation; use the normal approval mechanism, not a silent fallback
to another compiler/environment. Bound parallelism to the assignment and host.

## Generation and compiler checks

Verify `PTO_PYTHON` from the configured binding ABI (CPython 3.10 at setup), not
from the runtime package version. The original guide used the old simulator
venv for generation; the newer runtime preference does not prove binding ABI.

```bash
export PTO_PYTHON="${PTO_PYTHON:-$HOME/.venv/npuir-sim-system/bin/python3}"
export PYTHONPATH="$PTOAS_BUILD/python:$ASCEND_NPU_IR_ROOT/third-party/ptoas/ptodsl${PYTHONPATH:+:$PYTHONPATH}"
export PTOAS_BIN="$PTOAS_BUILD/tools/ptoas/ptoas"
"$PTO_PYTHON" -c 'import sys, ptodsl; from ptoas.mlir import ir; print(sys.executable, ptodsl.__file__, ir.__file__, sep="\n")'
"$PTO_PYTHON" "$CUBE/mmadl1_ptodsl.py" --self-test
"$PTO_PYTHON" "$CUBE/mmadl1_ptodsl.py" --help
```

Use the discovered target instantiation key and redirect generation to scratch.
For an existing concrete example:

```bash
"$PTO_PYTHON" "$CUBE/mmadl1_ptodsl.py" --emit-instantiation mmadl1_f16_f32_nn > "$PTODSL_RUN_DIR/mmadl1_f16_f32_nn.mlir"
diff -u "$INST/mmadl1_f16_f32_nn.mlir" "$PTODSL_RUN_DIR/mmadl1_f16_f32_nn.mlir"
"$NPUIR_BUILD/bin/llvm-lit" -v "$CONVERSION_TESTS/HIVMTemplatesToPTO/mmadl1-specializations-ptodsl.mlir"
"$PTO_PYTHON" "$CUBE/mmadl1_ptodsl.py" --emit-mlir --specialization f8e4m3_f32_nn --m 13 --k 17 --n 9 > "$PTODSL_RUN_DIR/probe.mlir"
"$PTO_PYTHON" "$PTOAS_BIN" --pto-arch=a5 --pto-backend=vpto --pto-level=level3 --emit-vpto "$PTODSL_RUN_DIR/probe.mlir" -o "$PTODSL_RUN_DIR/probe.vpto.mlir"
test -s "$PTODSL_RUN_DIR/probe.vpto.mlir"
```

Choose the target's test/probe instead of treating these example symbols as
mandatory. Follow the exact test `RUN:` pipeline when debugging raw IR. Broaden
to affected conversion directories after focused checks when shared changes
warrant it; `check-bishengir` and unrelated broad suites are not automatic gates.

## Runtime environment

Read [the 3.6 handoff](../../bridge/memory/triton-ascend-3.6-shared-a5-2026-10-22.md)
and [simulator workflow](../../NPUIR/coding-guide/simulator-workflow.md).
At setup the project prefers the 3.6 candidate on this server, superseding the
older source script's default venv. Verify equivalent setup on other servers.

```bash
export CANN_ROOT="${CANN_ROOT:-${ASCEND_HOME_PATH:-}}"
test -f "$CANN_ROOT/set_env.sh"
export NPU_IR_ROOT="$ASCEND_NPU_IR_ROOT"
export NPU_IR_SIM_VENV="${NPU_IR_SIM_VENV:-$HOME/.venv/npuir-sim-3.6-candidate}"
source "$PLANNER_ROOT/NPUIR/tools/source_npuir_simulator_env.sh"
export RUNTIME_PYTHON="$NPU_IR_SIM_VENV/bin/python"
export TRITON_NPU_COMPILER_PATH="$NPUIR_BUILD/install/bin"
export BISHENG_INSTALL_PATH="$CANN_ROOT/tools/bishengir/bin"
export TRITON_PTOAS_PATH="$PTOAS_BIN"
export SIM_SOC="${SIM_SOC:-Ascend950PR_9589}"
export PYTEST_ADDOPTS="-o cache_dir=$PTODSL_RUN_DIR/pytest-cache ${PYTEST_ADDOPTS:-}"
"$RUNTIME_PYTHON" -c 'import sys, torch, torch_npu, triton; print(sys.executable); print(triton.__file__)'
```

Verify imported paths, installed shared A5 patch provenance, CANN tools, compiler
paths and supported SOC. Missing setup is an environment limitation; do not
silently install or overwrite the shared venv. Runtime may need a different
`PYTHONPATH` from generation; inspect redirects before running both in one shell.

## Two-shape example, direct script

Replace `f16-nn` and module/filters with the target. Inspect its current matrix
and expected count first; this example is two cases per flow.

```bash
export MMADL1_INSTANCE_FILTER=f16-nn
export MMADL1_SHAPE_FILTER=small-b16,native-b64
export NATIVE_RUN="$PTODSL_RUN_DIR/native"
export BRIDGE_RUN="$PTODSL_RUN_DIR/bridge"
mkdir -p "$NATIVE_RUN"/{cache,dump,evidence,logs,profile}
mkdir -p "$BRIDGE_RUN"/{cache,dump,evidence,logs,profile}
set -o pipefail
(
  export TRITON_CACHE_DIR="$NATIVE_RUN/cache"
  export TRITON_DUMP_DIR="$NATIVE_RUN/dump"
  export TEMPLATE_TEST_EVIDENCE_DIR="$NATIVE_RUN/evidence"
  export ASCEND_PROCESS_LOG_PATH="$NATIVE_RUN/logs"
  export TRITON_ASCEND_COMPILE_FLOW=npuir
  unset BISHENGIR_ENABLE_PTOAS_BRIDGE BISHENGIR_PTOAS_BRIDGE_MODE
  msprof op simulator --kernel-name='*' --soc-version="$SIM_SOC" --core-id=0 --output="$NATIVE_RUN/profile" "$RUNTIME_PYTHON" "$MMAD_RUNTIME" 2>&1 | tee "$NATIVE_RUN/run.log"
)
```

Inspect native PASS lines, unique IDs and exact native selections before the
bridge command. Proceed with identical configuration only after a valid baseline.

```bash
(
  export TRITON_CACHE_DIR="$BRIDGE_RUN/cache"
  export TRITON_DUMP_DIR="$BRIDGE_RUN/dump"
  export TEMPLATE_TEST_EVIDENCE_DIR="$BRIDGE_RUN/evidence"
  export ASCEND_PROCESS_LOG_PATH="$BRIDGE_RUN/logs"
  export TRITON_ASCEND_COMPILE_FLOW=ptoas
  export BISHENGIR_ENABLE_PTOAS_BRIDGE=1
  export BISHENGIR_PTOAS_BRIDGE_MODE=ptodsl
  export FALLBACK=1
  export PTOAS_AICORE_LL_MODULE="$NPUIR_BUILD/install/lib/meta_op.aic.c310.bc"
  msprof op simulator --kernel-name='*' --soc-version="$SIM_SOC" --core-id=0 --output="$BRIDGE_RUN/profile" "$RUNTIME_PYTHON" "$MMAD_RUNTIME" 2>&1 | tee "$BRIDGE_RUN/run.log"
)
rg '^PASS instance=' "$NATIVE_RUN/run.log" "$BRIDGE_RUN/run.log"
rg -n 'func.call @(__pto_)?mma_tile_half_to_float\(' "$BRIDGE_RUN/evidence"
```

Check expected case counts, target symbol AND materialized body; inspect all
remaining native calls. `msprof` can return zero without child completion.
Use fresh run directories for additional runs, not an old cache. Full target
matrix: unset the applicable SHAPE filter, recalculate the current count and
repeat within the assignment. For pytest, first collect with `-k` or exact node
IDs; direct-script filters do not prune import-time `TEST_CASES`. Hardware uses
the same modules without `msprof`, verified hardware CANN libraries and a real
A5 device. Do not report hardware passes from this simulator recipe.

## October 26 local environment and freshness lessons

Rebuild BOTH targets in the recipe above. Building only bishengir-compile leaves
lit's bishengir-opt stale. Refresh the installed prefix before simulator runs;
compare source, build-tree and installed resource contents. An updated binary
with old resources (or vice versa) is not a coherent validation environment.

At this session, build-ptoas/python imported a package missing ptoas._loader;
putting the source package first then failed to find ptoas._core. The installed
CPython 3.10 package worked for generation with:

```bash
export PYTHONPATH="$PTOAS_BUILD/install${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$HOME/llvm-workspace/llvm-project/build-shared/lib:$PTOAS_BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 "$CUBE/mmadl1_ptodsl.py" --self-test
```

This is a server-local workaround, not permission to mix arbitrary bindings.
Verify import paths and the matching LLVM libraries first. Runtime setup can
clear PYTHONPATH; generation and runtime are separate environments. Fresh-shell
simulator wrappers in ~/.bashrc are `mmadl1_npuir` and `mmadl1_ptoas`, using
`npuir_sim_setup` and the npuir-sim-3.6-shared-a5 venv. Inspect their definitions
and CANN_ROOT before reuse. Local wrappers' tee/grep status can hide application
failures; inspect the complete run log and expected case count.

### PTOAS source versus interpreter path (2026-11-06)

For current bridge work use `$ASCEND_NPU_IR_ROOT/third-party/ptoas` and its corresponding AscendNPU-IR build directories; user explicitly reaffirmed this instead of standalone PTOAS_Markham. A configured Python executable may reside in a differently named virtual environment (current build-ptoas cache names PTOAS_Markham/.venv). This interpreter path does not select PTOAS source. Confirm CMAKE_HOME_DIRECTORY and load bindings/PTODSL from the intended submodule build; do not use standalone checkout tools or modules because of that environment name.

## 2026-11-06 — Active selected build directories (user correction)

Use AscendNPU-IR/build-selected-template-commits for NPU-IR and AscendNPU-IR/build-ptoas-selected for PTOAS, with their install/ prefixes. PTOAS source remains third-party/ptoas. Selected PTOAS cache records ~/.venv/npuir-sim-3.6-bridge-support/bin/python; use its python/ bindings plus submodule ptodsl in PYTHONPATH for generation. Existing fixpipe() uses these builds through ~/tmp/npuir-selected-cann92 compiler/PTOAS wrappers; retain that runtime setup. This supersedes the preceding task-specific build/ and build-ptoas/ command recommendations and their interpreter choice. No build/environment modification performed.
