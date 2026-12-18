#!/usr/bin/env bash
# Configure the same toolchain as npuir_sim_setup, without sourcing .bashrc.
set -e
fixpipe_tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fixpipe_root=$(cd "${ASCEND_NPU_IR_ROOT:-$HOME/AscendNPU-IR}" && pwd)
export ASCEND_NPU_IR_ROOT="$fixpipe_root"
export CANN_ROOT="${CANN_ROOT:-/home/a84369921/Ascend/cann-9.1.0-beta.3}"
fixpipe_build="${FIXPIPE_BUILD_DIR:-$fixpipe_root/build}"
fixpipe_ptoas_build="${FIXPIPE_PTOAS_BUILD_DIR:-$fixpipe_root/build-ptoas}"
fixpipe_python="${FIXPIPE_PYTHON:-$HOME/.venv/npuir-sim-3.6-bridge-support/bin/python}"
if [[ ! -x "$fixpipe_python" || ! -f "$CANN_ROOT/set_env.sh" ]]; then
    echo "Missing Python ($fixpipe_python) or CANN setup ($CANN_ROOT/set_env.sh)." >&2
    exit 2
fi
fixpipe_activate="$(dirname "$fixpipe_python")/activate"
if [[ -f "$fixpipe_activate" ]]; then
    source "$fixpipe_activate"
fi
source "$CANN_ROOT/set_env.sh"
export PYTHON_BIN="$fixpipe_python"
export TRITON_NPU_COMPILER_PATH="${FIXPIPE_COMPILER_DIR:-$fixpipe_build/install/bin}"
export TRITON_PTOAS_PATH="${FIXPIPE_PTOAS:-$fixpipe_ptoas_build/install/bin/ptoas}"
export PATH="$(dirname "$fixpipe_python"):$TRITON_NPU_COMPILER_PATH:$CANN_ROOT/tools/profiler/bin:$CANN_ROOT/tools/bisheng_compiler/bin:$CANN_ROOT/tools/bishengir/bin:$PATH"
fixpipe_mlir_dir=$(sed -n 's/^MLIR_DIR:[^=]*=//p' "$fixpipe_ptoas_build/CMakeCache.txt")
if [[ -d "$fixpipe_mlir_dir/../.." ]]; then
    export TRITON_PTOAS_LIBRARY_PATH="$(cd "$fixpipe_mlir_dir/../.." && pwd):$fixpipe_ptoas_build/lib"
    export LD_LIBRARY_PATH="$TRITON_PTOAS_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
fi
fixpipe_aicore_ll_module="${FIXPIPE_AICORE_LL_MODULE:-$fixpipe_build/install/lib/meta_op.aic.c310.bc}"
fixpipe_aivector_ll_module="${FIXPIPE_AIVECTOR_LL_MODULE:-$fixpipe_build/install/lib/meta_op.aiv.c310.bc}"
if [[ ! -f "$fixpipe_aicore_ll_module" && -f "$fixpipe_build/install/lib/meta_op.aic.c310.O2.bc" ]]; then
    fixpipe_aicore_ll_module="$fixpipe_build/install/lib/meta_op.aic.c310.O2.bc"
fi
if [[ ! -f "$fixpipe_aivector_ll_module" && -f "$fixpipe_build/install/lib/meta_op.aiv.c310.O2.bc" ]]; then
    fixpipe_aivector_ll_module="$fixpipe_build/install/lib/meta_op.aiv.c310.O2.bc"
fi
export PTOAS_AICORE_LL_MODULE="$fixpipe_aicore_ll_module"
export PTOAS_AIVECTOR_LL_MODULE="$fixpipe_aivector_ll_module"
export PYTHONNOUSERSITE=1
export TRITON_BISHENGIR_DISABLE_LIB_CALL_NOINLINE=1 TRITON_SIMULATOR_CLEAN_EXIT=1
export FALLBACK="${FALLBACK:-1}"
export TRITON_ALWAYS_COMPILE=1 TRITON_DEBUG=1 PYTHONUNBUFFERED=1
unset PYTHONPATH TRITON_ASCEND_ARCH TRITON_DISABLE_FFTS PYTEST_ADDOPTS
ulimit -Sn 65536
exec "$fixpipe_python" "$fixpipe_tools/run_fixpipe_parallel.py" "$@"
