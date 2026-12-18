# NPU-IR → PTOAS handoff

Snapshot from the local checkouts on 2026-12-17.

## Work completed and baseline

- **Shared branch** — `wilsoncxfeng/AscendNPU-IR:master` at `f85c8def3`
  includes the template batch, PTOAS sync, and SET2D L1 fills. The inspected
  feature tip `celine/merge-new-templates` at `31b117281` adds packed-bool
  copies (`81fd94ffa`), FP8 row-store strides (`70a80f711`), and additional
  AVE-to-VMI compatibility and conversion tests (`31b117281`). Those three
  commits were outside the last fetched master.
- **Pins** — Ascend LLVM `95c4693447af`, PTOAS `8ac16f8e8`, PTO LLVM
  `fa2fd1f75d74`. AscendNPU-IR uses Ascend LLVM. Standalone PTOAS and PTODSL
  bindings use PTO LLVM. Pass textual MLIR between the two toolchains.
- **Main code** — Generators and native reference bodies live under
  `bishengir/lib/Template/lib/RegBase/{Cube,Vector}`. Selection, adapters,
  imports and resource registration are in
  `bishengir/lib/Conversion/HIVMTemplatesToPTO`. AVE lowering and bridge
  finalization are in `bishengir/lib/Conversion/HIVMAVEToPTOASVMI`.
- **Bridge integration** — Registered the generated templates and added
  adapters for their operands and results. The I64 adapter preserves the
  shared vector layout used by native CCE fallback calls.
- **Validation coverage** — Added conversion tests for template selection and
  ABI, plus native/PTOAS runtime cases for numerical checks. The final
  compatibility commit still needs a fresh build and focused test run.

## Implemented templates

The feature checkout contains **128 registered resources** (47 Cube and
81 vector). The names below are taken directly from the exported
helper symbols, with the common `__pto_` prefix omitted. Add that prefix for the full
MLIR symbol. Expand grouped suffixes only within their row.

### Cube

| Family | Instance names |
| --- | --- |
| MmadL1 (28) | Bases `mma_tile_half_to_float`, `mma_tile_bfloat16_t_to_float`, `mma_tile_float8_e4m3_t_to_float`, `mma_tile_float8_e5m2_t_to_float`, `mma_tile_float_to_float`, `mma_tile_int8_t_to_int32_t`. For each base, use the bare name or append `_ta`, `_tb`, or `_ta_tb`. For the four `mma_tile_float_to_float` forms, also append `_hf32` after any transpose suffix. |
| ND2NZ (6) | `nd2nz_{T}` where `{T}` is `bfloat16_t`, `float`, `float8_e4m3_t`, `float8_e5m2_t`, `half`, `int8_t` |
| SET2D L1 fill (4) | `set_l1_2d_{T}` where `{T}` is `bfloat16_t`, `float`, `half`, `int8_t` |
| Fixpipe (9) | `fixpipe_normal_float_to_float_4d_to_4d_cbuf`, `fixpipe_nz2dn_dual_float_to_float_4d_to_2d_ubuf`, `fixpipe_nz2nd_dual_float_to_float_4d_to_2d_ubuf`, `fixpipe_nz2nd_dual_int32_t_to_int32_t_4d_to_2d_ubuf`, `fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm`, `fixpipe_nz2nd_float_to_float_4d_to_2d_gm`, `fixpipe_nz2nd_float_to_float_4d_to_2d_ubuf`, `fixpipe_nz2nd_int32_t_to_int32_t_4d_to_2d_gm`, `fixpipe_nz2nd_int32_t_to_int32_t_4d_to_2d_ubuf` |

### Vector

| Family | Instance names |
| --- | --- |
| UB → CBUF 1D (4) | `copy_ubuf_to_cbuf_1d_{T}` where `{T}` is `bfloat16_t`, `float`, `half`, `int8_t` |
| UB → CBUF 2D (5) | `copy_ubuf_to_cbuf_2d_{T}` where `{T}` is `bfloat16_t`, `float`, `float8_e4m3_t`, `float8_e5m2_t`, `half` |
| UB → UB 1D (7) | `copy_ubuf_to_ubuf_1d_{T}` where `{T}` is `bfloat16_t`, `float`, `half`, `int16_t`, `int32_t`, `int64_t`, `int8_t` |
| UB → UB 2D (5) | `copy_ubuf_to_ubuf_2d_{T}` where `{T}` is `bfloat16_t`, `float`, `half`, `int32_t`, `int8_t` |
| GM → UB 1D (7) | `load_gm_to_ubuf_1d_{T}` where `{T}` is `bfloat16_t`, `float`, `half`, `int16_t`, `int32_t`, `int64_t`, `int8_t` |
| GM → UB 2D (7) | `load_gm_to_ubuf_2d_{T}` where `{T}` is `bfloat16_t`, `float`, `half`, `int16_t`, `int32_t`, `int64_t`, `int8_t` |
| GM → UB 3D (4) | `load_gm_to_ubuf_3d_{T}` where `{T}` is `bfloat16_t`, `half`, `int32_t`, `int64_t` |
| UB → GM 1D (7) | `store_ubuf_to_gm_1d_{T}` where `{T}` is `bfloat16_t`, `float`, `half`, `int16_t`, `int32_t`, `int64_t`, `int8_t` |
| UB → GM 2D (7) | `store_ubuf_to_gm_2d_{T}` where `{T}` is `bfloat16_t`, `float`, `half`, `int16_t`, `int32_t`, `int64_t`, `int8_t` |
| UB → GM 3D (6) | `store_ubuf_to_gm_3d_{T}` where `{T}` is `bfloat16_t`, `float`, `half`, `int32_t`, `int64_t`, `int8_t` |
| Cumsum (6) | `cumsum_1d_float_dim0`, `cumsum_2d_f32_dim0`, `cumsum_2d_float_dim0`, `cumsum_2d_float_dim0_comp`, `cumsum_2d_float_dim1`, `cumsum_3d_float_dim1` |
| I64 vector (16) | `cast_int32_t_to_int64_t`, `cast_int64_t_to_int32_t`, `masked_store_NORM_B64_int64_t_rank1`, `masked_store_ONEPT_B64_int64_t_rank0`, `vabs_int64_t`, `vadd_int64_t`, `vadds_int64_t`, `vbr_int64_t`, `vcadd_int64_t`, `vdups_int64_t`, `vload_BRC_B64_int64_t_rank0`, `vload_BRC_B64_int64_t_rank1`, `vload_NORM_int64_t_rank1`, `vmul_int64_t`, `vmuls_int64_t`, `vsub_int64_t` |

Run the inventory for exact resource filenames and full exported symbols.
Use the generator or adapter mapping for native CCE call names.

```bash
python3 ~/Planner/ptodsl-agents/scripts/inventory.py --root ~/AscendNPU-IR
```

## Open work and dependency issues

Detailed follow-up notes, reproducers, and status are indexed in
[`bridge/template-follow-ups/`](../template-follow-ups/README.md).

| Type | Owner | Issue and next step |
| --- | --- | --- |
| Missing implementation | Bridge and native ABI | **MmadL1/Fixpipe unit-flag groups.** PTODSL already handles the unit-flag mode on supported paths. Forward the additional `unit_flag_group_id` through both adapters and reproduce the native shared-state resolver, including partial-tile synchronization and marker clearing. Mixed CCE/PTODSL producer-consumer pairs must share compatible state. Test modes 0/2/3, full/partial tiles and repeated groups. [Group coordination](../template-follow-ups/02-mmadl1-fixpipe-missing-unit-flag-group-coordination.md) |
| NPU-IR blocker | NPU-IR | **InlineFixpipe drops controls** when replacing NZ2ND with NZ2NZ for L1 split/merge. The replacement loses `quant_scale`, `unit_flag_cond`, `unit_flag_mode` and `unit_flag_group_id`. The local fix was reverted in favor of the upstream pass. Coordinate an NPU-IR fix and validate both flows. [Reproducer and status](../template-follow-ups/04-fixpipe-missing-controls-in-nz2nz-replacement.md) |
| PTOAS blocker | PTOAS | **Normal F32 → BF16 L0C-to-CBUF Fixpipe.** The recorded generation failure comes from NZ2NZ verification requiring an F32 destination. Recheck on the pinned build, then resolve destination typing, verifier and intrinsic lowering before enabling the resource. [Compatibility note](../designs/fixpipe-normal-f32-bf16-cbuf-compatibility.md) |
| PTOAS regression to retest | PTOAS and bridge | **Masked UB-store alignment.** The bridge has a workaround that branches stores on selected UB pointers. Separately, the I32 permuted UB→GM testcase hit a proof failure on an aligned base plus a dynamic offset divisible by 32 bytes. The new pin contains alignment changes. Rerun both reproducers before filing a backend gap or removing the workaround. [Selected pointers](../template-follow-ups/03-fixpipe-ptoas-blocker-selected-pointer-alignment.md) · [Scaled offsets](../template-follow-ups/05-store-ptoas-blocker-i32-permuted-masked-store-alignment.md) |
| Resolved dependency | PTOAS | **A5 `PIPE_S` intra-block set/wait is resolved in source.** Fix `eeaec5154` (#1734) is in the pinned revision. Rebuild or select the matching PTOAS binary before retesting. |
| Setup issue | PTOAS | Fresh recursive submodule setup can still fail because PTOAS tracks `3rdparty/VfSimulator` without a URL in `.gitmodules`. Use top-level `git submodule update --init` and coordinate simulator setup separately if required. |
| Missing coverage | Bridge | **Missing variants and unsupported configurations.** Packed signed-I4 MmadL1 needs separate packed-layout work if required. Recheck batched/bias/result forms, ND2NZ stride/padding/layout cases and Fixpipe split/quantization controls against fresh Q2 IR. I64 rank-3 broadcast and NORM rank-0 / ONEPT rank-1 stores have no registered PTODSL resources in this snapshot. [I4 analysis](mmadl1_i4_pto_support_analysis.md) · [Historical Q2 gaps](q2_triton_template_coverage_gaps.md) |
| Compatibility gaps to triage | Cross-project | **Other AVE/VMI and SIMT gaps.** The compatibility tracker records predicate memory, masked conversions, alignment and other contract differences. The SIMT inventory covers separate instruction, type and ABI gaps. Recheck the exact failing IR on the current pins before assigning ownership or claiming an upstream fix is pending. [Compatibility tracker](../designs/ave-ptoas-vmi-compatibility-tracker.md) · [SIMT inventory](ptoas-simt-support-gaps.md) |

## How to run tests

### 1. Build and install the compilers

Build AscendNPU-IR so the tests use the current compiler and template
resources. Rebuild PTOAS if its pin changed or its installed build is stale.
Set the paths below for your machine. Use the setup guide for a new environment
or unconfigured build tree. [Build and run guide](../../ptodsl-agents/references/build-run.md) ·
[Environment setup](common-python-environment-installation.md)

```bash
export PLANNER_ROOT="$HOME/Planner"
export ASCEND_NPU_IR_ROOT="$HOME/AscendNPU-IR"
export NPUIR_BUILD="$ASCEND_NPU_IR_ROOT/build-selected-template-commits"
export PTOAS_BUILD="$ASCEND_NPU_IR_ROOT/build-ptoas-selected"

git -C "$ASCEND_NPU_IR_ROOT" rev-parse HEAD
git -C "$ASCEND_NPU_IR_ROOT" submodule status
cmake --build "$NPUIR_BUILD" --target bishengir-opt bishengir-compile -j4 &&
cmake --install "$NPUIR_BUILD" --component bishengir-publish-products
```

If the PTOAS pin changed or its installed build is stale, rebuild it too.

```bash
cmake --build "$PTOAS_BUILD" -j4 &&
cmake --install "$PTOAS_BUILD"
```

### 2. Run conversion tests

These lit tests check template selection, call ABI, and lowered IR. To run
one test, give `llvm-lit` its `.mlir` path.

```bash
"$NPUIR_BUILD/bin/llvm-lit" -sv \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMAVEToPTOASVMI"
```

### 3. Run numerical tests in both flows

These A5 simulator tests check the selected template and compare its
output against a numerical reference. This example runs the rank-0 I64
broadcast load through each compiler flow.

```bash
cd "$PLANNER_ROOT"
export SIM_PYTHON="$HOME/.venv/npuir-sim-3.6-bridge-support/bin/python"
export CANN_ROOT="${CANN_ROOT:-/home/a84369921/Ascend/cann-9.1.0-beta.3}"
export I64_BUILD_DIR="$NPUIR_BUILD"
export I64_PTOAS_BUILD_DIR="$PTOAS_BUILD"
export I64_COMPILER_DIR="$NPUIR_BUILD/install/bin"
export I64_PTOAS="$PTOAS_BUILD/install/bin/ptoas"
export I64_PYTHON="$SIM_PYTHON"
```

**NPU-IR example**

```bash
bash bridge/tools/run_dma_i64_parallel.sh --flow npuir --jobs 1 \
  --instances vload_BRC_B64_int64_t_rank0 --shapes native-v64 --masks all
```

**PTOAS example**

```bash
bash bridge/tools/run_dma_i64_parallel.sh --flow ptoas --jobs 1 \
  --instances vload_BRC_B64_int64_t_rank0 --shapes native-v64 --masks all
```

Omit the three filters to run the I64 DMA matrix. From the Planner root,
run the script for your family with `bash bridge/tools/<script> --flow npuir --jobs 2`
or use `--flow ptoas` for the bridge path. Check the wrapper's build and
Python settings before running it on a new machine.

| Template family | Parallel runner in `bridge/tools/` |
| --- | --- |
| MmadL1 | `run_mmadl1_parallel.sh` |
| ND2NZ | `run_nd2nz_parallel.sh` |
| Fixpipe | `run_fixpipe_parallel.sh` |
| SET2D L1 fill | `run_set2d_parallel.sh` |
| UB → CBUF | `run_copy_ubuf_to_cbuf_1d_parallel.sh`, `run_copy_ubuf_to_cbuf_2d_parallel.sh` |
| UB → UB | `run_copy_ubuf_to_ubuf_1d_parallel.sh`, `run_copy_ubuf_to_ubuf_2d_parallel.sh` |
| GM → UB | `run_load_gm_to_ubuf_1d_parallel.sh`, `run_load_gm_to_ubuf_2d_parallel.sh`, `run_load_gm_to_ubuf_3d_parallel.sh` |
| I64 arithmetic | `run_arithmetic_i64_parallel.sh` |
| I64 casts | `run_conversion_i64_parallel.sh` |
| I64 loads, stores, and broadcasts | `run_dma_i64_parallel.sh` |
| I64 sum reduction | `run_reduction_i64_parallel.sh` |

The four I64 entry points call the shared `run_i64_parallel.sh` wrapper.
Keep them with their Python runner files and `i64_parallel_utils.py`.

#### Test the parallel runners

Run these checks when changing case discovery, filters, parallel job isolation,
timeout handling, or failure reporting. The five `test_run_*_parallel.py` files
use Python's built-in `unittest` and mock profiler processes. They need the
AscendNPU-IR checkout for the testcase catalogs and run without an NPU.

```bash
cd "$PLANNER_ROOT"
export ASCEND_NPU_IR_ROOT="$HOME/AscendNPU-IR"
python3 -m unittest discover -s bridge/tools -p 'test_run_*_parallel.py' -v
```

#### Run a targeted Q2 case in the A5 simulator

Use `run_q2_simulator.sh` for a local reproduction. It sources the simulator
environment, then launches `run_q2_simulator.py` under `msprof op simulator`.
Set `CANN_ROOT` to your simulator-compatible CANN installation as above.
This wrapper expects the installed compiler under
`$NPU_IR_ROOT/build/install/bin`. For the PTODSL comparison, configure the
matching PTOAS executable and libraries using the build guide in step 1.

```bash
cd "$PLANNER_ROOT"
export NPU_IR_ROOT="$ASCEND_NPU_IR_ROOT"
export NPU_IR_SIM_VENV="$HOME/.venv/npuir-sim-3.6-bridge-support"
export Q2_ROOT="$HOME/Q2TritonKernel"
export TRITON_NPU_COMPILER_PATH="$NPU_IR_ROOT/build/install/bin"
export TRITON_PTOAS_PATH="$PTOAS_BUILD/install/bin/ptoas"

bash bridge/tools/run_q2_simulator.sh --backend cce --kernel solve_tril
bash bridge/tools/run_q2_simulator.sh --backend ptodsl --kernel solve_tril
```

These commands run the small built-in correctness case. To reproduce an
original Q2 pytest testcase, replace `--kernel solve_tril` with
`--pytest-node '<exact pytest node ID>'`. The wrapper prints the output
directory containing `run.log`, profiles, and dumps.

### 4. Run Q2 tests in Docker on A5 hardware

The Q2 runner executes existing Triton operator tests on the A5 device.
Build and start the container on the A5 host, then run the suite separately
with NPU-IR and PTOAS selected.

**Build the image on the A5 host**

These commands reproduce the recorded `f85c8def3` compiler baseline. Set
`NPU_IR_REF` to the revision you intend to test. The Dockerfile and build
context come from the A5 environment. Set their paths to your copies.

```bash
export NPU_IR_REF=f85c8def3
export IMAGE="bridge-test:$(id -un)-${NPU_IR_REF}"
export BASE_DOCKER_DIR=/home/m00967009/Workspace/bridge-test
export DOCKERFILE="$HOME/Dockerfile.bridge-test.http1"

docker build --network=host --progress=plain \
  -f "$DOCKERFILE" -t "$IMAGE" \
  --build-arg "NPU_IR_REF=$NPU_IR_REF" \
  --build-arg http_proxy= --build-arg HTTP_PROXY= \
  --build-arg https_proxy= --build-arg HTTPS_PROXY= \
  --build-arg all_proxy= --build-arg ALL_PROXY= \
  --build-arg "CONTAINER_USER=$(id -un)" \
  --build-arg "CONTAINER_UID=$(id -u)" \
  --build-arg "CONTAINER_GID=$(id -g)" \
  --build-arg BUILD_JOBS=4 "$BASE_DOCKER_DIR"
```

**Start the container with the NPU devices and project mounts**

Set `HOST_NPUIR_ROOT` to the host checkout used by your setup. The recorded
command used a lowercase `ascendnpu-ir` path on A5. Mounting it makes its
files available inside the container. Confirm the compiler selected by the
container points to the build you intend to test.

```bash
export PLANNER_ROOT="$HOME/Planner"
export Q2_ROOT="$HOME/Q2TritonKernel-main"
export HOST_NPUIR_ROOT="$HOME/ascendnpu-ir"

docker run --rm -u 0:0 -it --privileged --net=host --ipc=host \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci_manager --device /dev/hisi_hdc --device /dev/udmabuf \
  --volume /usr/local/dcmi:/usr/local/dcmi:ro \
  --volume /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  --volume /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  --volume /usr/local/Ascend/driver/topo:/usr/local/Ascend/driver/topo:ro \
  --volume /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  --volume /etc/ascend_install.info:/etc/ascend_install.info:ro \
  --volume "$Q2_ROOT:$Q2_ROOT:ro" \
  --volume "$PLANNER_ROOT:$PLANNER_ROOT:rw" \
  --volume "$HOST_NPUIR_ROOT:$HOST_NPUIR_ROOT" \
  -e PLANNER_ROOT -e Q2_ROOT -e HOST_NPUIR_ROOT \
  -e HTTP_PROXY -e http_proxy -e HTTPS_PROXY -e https_proxy "$IMAGE"
```

**Run Q2 inside the container**

Define these two shell functions once inside the container. They reproduce
the flow selection without requiring your original `.bashrc`.

```bash
npuir_flow() {
  export TRITON_ASCEND_COMPILE_FLOW=npuir BISHENGIR_ENABLE_PTOAS_BRIDGE=0
  unset BISHENGIR_PTOAS_BRIDGE_MODE FALLBACK
}

ptoas_flow() {
  export TRITON_ASCEND_COMPILE_FLOW=ptoas BISHENGIR_ENABLE_PTOAS_BRIDGE=1
  export BISHENGIR_PTOAS_BRIDGE_MODE=ptodsl FALLBACK=1
}
```

Both examples run `fla_perf` with hardware IR dumps and all autotune
configurations. Remove `--pattern '*/fla_perf/*'` to select the entire Q2
suite.

**NPU-IR example**

```bash
cd "$PLANNER_ROOT"
npuir_flow
mkdir -p Q2Results/npuir-flow/run_logs
HARDWARE_DUMP_TEMPLATE_IR=1 msopprof python3 \
  bridge/tools/run_q2_q3_hardware_tests.py --repo q2 --q2-root "$Q2_ROOT" \
  --pattern '*/fla_perf/*' --all-autotune-configs --jobs 4 --timeout 3600 \
  > Q2Results/npuir-flow/run_logs/msopprof_fla_perf.log 2>&1
```

**PTOAS example**

```bash
cd "$PLANNER_ROOT"
ptoas_flow
mkdir -p Q2Results/ptoas-flow/run_logs
HARDWARE_DUMP_TEMPLATE_IR=1 msopprof python3 \
  bridge/tools/run_q2_q3_hardware_tests.py --repo q2 --q2-root "$Q2_ROOT" \
  --pattern '*/fla_perf/*' --all-autotune-configs --jobs 4 --timeout 3600 \
  > Q2Results/ptoas-flow/run_logs/msopprof_fla_perf.log 2>&1
```

The standalone Cumsum and UB-to-GM numerical tests can also run inside the
container. In a shell with the desired flow variables set as above, run:

```bash
runtime="$HOST_NPUIR_ROOT/bishengir/test/Integration/PTOASBridge/template_runtime/a5"
python3 -m pytest -q \
  "$runtime"/Vector/Cumulative/native-instances/test_cumsum_{1d,2d,3d}.py \
  "$runtime"/Vector/DMA/native-instances/test_store_ubuf_to_gm_{1d,2d,3d}.py
```

## PTODSL agent toolkit

Use this toolkit to port a native CCE template, investigate a missing
instance or fallback, add focused tests, or resume an implementation from
saved evidence. You can assign the whole port or just one stage, such as
MLIR generation, compiler integration, or numerical validation.

### Start a session

```bash
cd ~/Planner/ptodsl-agents
codex
```

Start with the coordinator prompt below. Supply the exact native symbol
including its suffixes, the AscendNPU-IR checkout, and your validation scope
(compiler only, simulator, or A5 hardware). Include a failing testcase,
log, or nearby working instance when available. From another working
directory, use the explicit paths in the prompts so Codex can find the
toolkit. The roles can run sequentially in one session.

### What is in the toolkit

- **Roles** — Coordinator scopes the native contract and tracks evidence.
  Generator writes PTODSL and emits MLIR. Integration wires the registry,
  adapters and packaging. Conversion and runtime test roles prove selection,
  ABI and numerical behavior.
- **Files** — `agents/` defines roles, `.codex/agents/` loads custom agents,
  `.agents/skills/` contains workflows, and `READING.md` points each role
  to focused references. `memory/` stores decisions, per-instance status,
  task handoffs and lessons. `templates/` provides forms for updating it.
- **Execution** — Use the named agents where supported, or paste the prompt
  with explicit role paths and run the roles sequentially. Generate into
  scratch first. Record what was built, imported, lowered and run in the
  task notes so the next team can reuse evidence.
- **Transfer** — Include the entire `ptodsl-agents` directory, including
  hidden agent/skill folders, and relevant `bridge/tools` runners when
  publishing the handoff. Several of these files were staged or untracked
  in the inspected Planner checkout. Verify they are present in the copy
  the receiving team gets.
  [Toolkit README](../../ptodsl-agents/README.md) ·
  [Prompts](../../ptodsl-agents/PROMPTS.md) ·
  [Source map](../../ptodsl-agents/references/source-map.md)

### Copyable prompts

**Implement a template and leave execution to the requester**

```text
Read ~/Planner/ptodsl-agents/agents/coordinator/AGENT.md.
Follow the toolkit's READING.md on demand.

Implement these exact native CCE template instances as PTODSL replacements:
- <exact_instance_name>

Repository: ~/AscendNPU-IR
Branch: <expected_branch>

Inspect current source and staged and unstaged changes first. Follow the
closest existing implementation's structure, tables, probes, emitters,
adapters, and tests where native semantics permit. Reuse shared utilities
and preserve native fallback for unimplemented instances. Keep the change
focused. Do not modify native CCE implementations or PTOAS. Explain any
changes needed outside HIVMTemplatesToPTO.

Add conversion and runtime tests for exact instance selection, the
materialized PTODSL body, numerical results, and guard regions. Coverage
must exercise the requested instance.

I will run generation, builds, installation, tests, and simulators.
Provide exact commands and distinguish source inspection from executed
validation. Preserve my edits and staging. Do not commit or push.
Update relevant topic and task notes with verified findings and gaps.
Work sequentially unless I explicitly request subagents.
```

To delegate independent work, replace the last sentence with the following.

```text
Use subagents for independent work. Assign disjoint file ownership and
serialize edits to shared utilities, importers, and build/install prefixes.
```

Optional inputs include the closest existing instance, a path to the
native source or example IR, and required dtypes, layouts, masks, flags,
or shapes.

**Ask for a focused explanation**

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and follow the explanation route
in ~/Planner/ptodsl-agents/READING.md.

Explain <function, file, or snippet>. Read the relevant source and its
immediate callers or helpers. Load only the family-topic section needed
for context. Do not edit files, build, run tests, or create subagents.

My question: <question>
```

For I64 questions, point the agent to the relevant section of
[I64 topic notes](../../ptodsl-agents/memory/topics/i64.md).

**Quick prompt for an end-to-end port**

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and agents/coordinator/AGENT.md
under the toolkit root. Use the toolkit subagents to port <exact native
symbol> in <AscendNPU-IR checkout>. Generate and integrate the PTO MLIR,
rebuild and install the compiler, run conversion tests, and run the same
numerical cases in <simulator or A5> through native NPU-IR/CCE and
PTOAS/PTODSL. Save test evidence and any blocked checks in the task notes.
```

**Port and validate an instance end to end with subagents**

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and
~/Planner/ptodsl-agents/agents/coordinator/AGENT.md. Act as coordinator
and delegate to the toolkit subagents. Port <exact native CCE symbol>
on <AscendNPU-IR checkout and branch>. Use <reference implementation>
if available. Run tests in <simulator or physical A5 environment>.

1. Generator agent: inspect the native contract and ABI, implement the
   PTODSL source, and generate the exact MLIR instance.
2. Integration agent: wire template selection, the ABI adapter, and
   resource registration. Rebuild bishengir-opt and bishengir-compile,
   refresh the install prefix, and verify which PTOAS binary and
   installed resources the tests will use.
3. Conversion-test agent: add and run focused lit checks for the exact
   selected symbol, imported PTO body, and call ABI. Verify PTOAS can
   lower the imported helper through the supported backend path.
4. Runtime-test agent: run the same cases through native NPU-IR/CCE
   first and then through PTOAS/PTODSL. Verify template selection and
   numerical results in both flows. Start with two representative
   cases, then run the applicable instance matrix.

Coordinate build and install ownership to avoid concurrent changes to
the same prefix. Save commands, case counts, and evidence in the task
and instance notes. Report any blocked checks separately from passes.
```

This prompt explicitly requests subagents. The coordinator can use the
named custom agents when available or delegate using the toolkit role
files directly.

**Investigate a fallback or failing testcase**

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and
~/Planner/ptodsl-agents/agents/coordinator/AGENT.md.
Investigate <exact native symbol or testcase ID> in <checkout>. Use
<log or IR dump> to identify the first failure. Trace template selection,
the call ABI, and the imported resource. Report the failure and suggest
the smallest reproducer and validation commands. Investigation only.
```

**Resume a task or save a correction**

```text
Read ~/Planner/ptodsl-agents/AGENTS.md. Review <task note or instance record>
against the current checkout and reuse evidence that still applies.
Run the remaining checks within <validation scope>. Save <correction or
lesson> with its source or test evidence in the relevant memory note.
```

[More prompts for individual roles](../../ptodsl-agents/PROMPTS.md)
