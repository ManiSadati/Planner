#!/usr/bin/env bash
# Configure the same toolchain as npuir_sim_setup, without sourcing .bashrc.
set -e
mmadl1_tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mmadl1_root=$(cd "${ASCEND_NPU_IR_ROOT:-$HOME/AscendNPU-IR}" && pwd)
export ASCEND_NPU_IR_ROOT="$mmadl1_root"
export CANN_ROOT="${CANN_ROOT:-/home/a84369921/Ascend/cann-9.1.0-beta.3}"
mmadl1_build="${MMADL1_BUILD_DIR:-$mmadl1_root/build}"
mmadl1_ptoas_build="${MMADL1_PTOAS_BUILD_DIR:-$mmadl1_root/build-ptoas}"
mmadl1_python="${MMADL1_PYTHON:-$HOME/.venv/npuir-sim-3.6-bridge-support/bin/python}"
if [[ ! -x "$mmadl1_python" || ! -f "$CANN_ROOT/set_env.sh" ]]; then
    echo "Missing Python ($mmadl1_python) or CANN setup ($CANN_ROOT/set_env.sh)." >&2
    exit 2
fi
mmadl1_activate="$(dirname "$mmadl1_python")/activate"
if [[ -f "$mmadl1_activate" ]]; then
    source "$mmadl1_activate"
fi
source "$CANN_ROOT/set_env.sh"
export PYTHON_BIN="$mmadl1_python"
export TRITON_NPU_COMPILER_PATH="${MMADL1_COMPILER_DIR:-$mmadl1_build/install/bin}"
export TRITON_PTOAS_PATH="${MMADL1_PTOAS:-$mmadl1_ptoas_build/install/bin/ptoas}"
export PATH="$(dirname "$mmadl1_python"):$TRITON_NPU_COMPILER_PATH:$CANN_ROOT/tools/profiler/bin:$CANN_ROOT/tools/bisheng_compiler/bin:$CANN_ROOT/tools/bishengir/bin:$PATH"
mmadl1_mlir_dir=$(sed -n 's/^MLIR_DIR:[^=]*=//p' "$mmadl1_ptoas_build/CMakeCache.txt")
if [[ -d "$mmadl1_mlir_dir/../.." ]]; then
    export TRITON_PTOAS_LIBRARY_PATH="$(cd "$mmadl1_mlir_dir/../.." && pwd):$mmadl1_ptoas_build/lib"
    export LD_LIBRARY_PATH="$TRITON_PTOAS_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
fi
mmadl1_aicore_ll_module="${MMADL1_AICORE_LL_MODULE:-$mmadl1_build/install/lib/meta_op.aic.c310.bc}"
mmadl1_aivector_ll_module="${MMADL1_AIVECTOR_LL_MODULE:-$mmadl1_build/install/lib/meta_op.aiv.c310.bc}"
if [[ ! -f "$mmadl1_aicore_ll_module" && -f "$mmadl1_build/install/lib/meta_op.aic.c310.O2.bc" ]]; then
    mmadl1_aicore_ll_module="$mmadl1_build/install/lib/meta_op.aic.c310.O2.bc"
fi
if [[ ! -f "$mmadl1_aivector_ll_module" && -f "$mmadl1_build/install/lib/meta_op.aiv.c310.O2.bc" ]]; then
    mmadl1_aivector_ll_module="$mmadl1_build/install/lib/meta_op.aiv.c310.O2.bc"
fi
export PTOAS_AICORE_LL_MODULE="$mmadl1_aicore_ll_module"
export PTOAS_AIVECTOR_LL_MODULE="$mmadl1_aivector_ll_module"
export PYTHONNOUSERSITE=1
export TRITON_BISHENGIR_DISABLE_LIB_CALL_NOINLINE=1 TRITON_SIMULATOR_CLEAN_EXIT=1
export FALLBACK="${FALLBACK:-1}"
export TRITON_ALWAYS_COMPILE=1 TRITON_DEBUG=1 PYTHONUNBUFFERED=1
unset PYTHONPATH TRITON_ASCEND_ARCH TRITON_DISABLE_FFTS PYTEST_ADDOPTS
ulimit -Sn 65536
exec "$mmadl1_python" "$mmadl1_tools/run_mmadl1_parallel.py" "$@"
