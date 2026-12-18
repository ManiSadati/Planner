#!/usr/bin/env bash
# Configure the same toolchain as npuir_sim_setup, without sourcing .bashrc.
set -e
set2d_tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
set2d_root=$(cd "${ASCEND_NPU_IR_ROOT:-$HOME/AscendNPU-IR}" && pwd)
export ASCEND_NPU_IR_ROOT="$set2d_root"
export CANN_ROOT="${CANN_ROOT:-/home/a84369921/Ascend/cann-9.1.0-beta.3}"
set2d_build="${SET2D_BUILD_DIR:-$set2d_root/build}"
set2d_ptoas_build="${SET2D_PTOAS_BUILD_DIR:-$set2d_root/build-ptoas}"
set2d_python="${SET2D_PYTHON:-$HOME/.venv/npuir-sim-3.6-bridge-support/bin/python}"
if [[ ! -x "$set2d_python" || ! -f "$CANN_ROOT/set_env.sh" ]]; then
    echo "Missing Python ($set2d_python) or CANN setup ($CANN_ROOT/set_env.sh)." >&2
    exit 2
fi
set2d_activate="$(dirname "$set2d_python")/activate"
if [[ -f "$set2d_activate" ]]; then
    source "$set2d_activate"
fi
source "$CANN_ROOT/set_env.sh"
export PYTHON_BIN="$set2d_python"
export TRITON_NPU_COMPILER_PATH="${SET2D_COMPILER_DIR:-$set2d_build/install/bin}"
export TRITON_PTOAS_PATH="${SET2D_PTOAS:-$set2d_ptoas_build/install/bin/ptoas}"
export PATH="$(dirname "$set2d_python"):$TRITON_NPU_COMPILER_PATH:$CANN_ROOT/tools/profiler/bin:$CANN_ROOT/tools/bisheng_compiler/bin:$CANN_ROOT/tools/bishengir/bin:$PATH"
set2d_mlir_dir=$(sed -n 's/^MLIR_DIR:[^=]*=//p' "$set2d_ptoas_build/CMakeCache.txt")
if [[ -d "$set2d_mlir_dir/../.." ]]; then
    export TRITON_PTOAS_LIBRARY_PATH="$(cd "$set2d_mlir_dir/../.." && pwd):$set2d_ptoas_build/lib"
    export LD_LIBRARY_PATH="$TRITON_PTOAS_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
fi
set2d_aicore_ll_module="${SET2D_AICORE_LL_MODULE:-$set2d_build/install/lib/meta_op.aic.c310.bc}"
set2d_aivector_ll_module="${SET2D_AIVECTOR_LL_MODULE:-$set2d_build/install/lib/meta_op.aiv.c310.bc}"
if [[ ! -f "$set2d_aicore_ll_module" && -f "$set2d_build/install/lib/meta_op.aic.c310.O2.bc" ]]; then
    set2d_aicore_ll_module="$set2d_build/install/lib/meta_op.aic.c310.O2.bc"
fi
if [[ ! -f "$set2d_aivector_ll_module" && -f "$set2d_build/install/lib/meta_op.aiv.c310.O2.bc" ]]; then
    set2d_aivector_ll_module="$set2d_build/install/lib/meta_op.aiv.c310.O2.bc"
fi
export PTOAS_AICORE_LL_MODULE="$set2d_aicore_ll_module"
export PTOAS_AIVECTOR_LL_MODULE="$set2d_aivector_ll_module"
export PYTHONNOUSERSITE=1
export TRITON_BISHENGIR_DISABLE_LIB_CALL_NOINLINE=1 TRITON_SIMULATOR_CLEAN_EXIT=1
export FALLBACK="${FALLBACK:-1}"
export TRITON_ALWAYS_COMPILE=1 TRITON_DEBUG=1 PYTHONUNBUFFERED=1
unset PYTHONPATH TRITON_ASCEND_ARCH TRITON_DISABLE_FFTS PYTEST_ADDOPTS
ulimit -Sn 65536
exec "$set2d_python" "$set2d_tools/run_set2d_parallel.py" "$@"
