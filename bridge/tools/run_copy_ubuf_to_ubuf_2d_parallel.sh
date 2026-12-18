#!/usr/bin/env bash
# Configure the same toolchain as npuir_sim_setup, without sourcing .bashrc.
set -e
copy_ub_tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
copy_ub_root=$(cd "${ASCEND_NPU_IR_ROOT:-$HOME/AscendNPU-IR}" && pwd)
export ASCEND_NPU_IR_ROOT="$copy_ub_root"
export CANN_ROOT="${CANN_ROOT:-/home/a84369921/Ascend/cann-9.1.0-beta.3}"
copy_ub_build="${COPY_UB_BUILD_DIR:-$copy_ub_root/build-selected-template-commits}"
copy_ub_ptoas_build="${COPY_UB_PTOAS_BUILD_DIR:-$copy_ub_root/build-ptoas-selected}"
copy_ub_python="${COPY_UB_PYTHON:-$HOME/.venv/npuir-sim-3.6-bridge-support/bin/python}"
if [[ ! -x "$copy_ub_python" || ! -f "$CANN_ROOT/set_env.sh" ]]; then
    echo "Missing Python ($copy_ub_python) or CANN setup ($CANN_ROOT/set_env.sh)." >&2
    exit 2
fi
copy_ub_activate="$(dirname "$copy_ub_python")/activate"
if [[ -f "$copy_ub_activate" ]]; then
    source "$copy_ub_activate"
fi
source "$CANN_ROOT/set_env.sh"
export PYTHON_BIN="$copy_ub_python"
export TRITON_NPU_COMPILER_PATH="${COPY_UB_COMPILER_DIR:-$HOME/tmp/npuir-selected-cann92}"
export TRITON_PTOAS_PATH="${COPY_UB_PTOAS:-$HOME/tmp/npuir-selected-cann92/ptoas}"
export PATH="$(dirname "$copy_ub_python"):$TRITON_NPU_COMPILER_PATH:$CANN_ROOT/tools/profiler/bin:$CANN_ROOT/tools/bisheng_compiler/bin:$CANN_ROOT/tools/bishengir/bin:$PATH"
copy_ub_mlir_dir=$(sed -n 's/^MLIR_DIR:[^=]*=//p' "$copy_ub_ptoas_build/CMakeCache.txt")
if [[ -d "$copy_ub_mlir_dir/../.." ]]; then
    export TRITON_PTOAS_LIBRARY_PATH="$(cd "$copy_ub_mlir_dir/../.." && pwd):$copy_ub_ptoas_build/lib"
    export LD_LIBRARY_PATH="$TRITON_PTOAS_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
fi
copy_ub_aicore_ll_module="${COPY_UB_AICORE_LL_MODULE:-$copy_ub_build/install/lib/meta_op.aic.c310.bc}"
copy_ub_aivector_ll_module="${COPY_UB_AIVECTOR_LL_MODULE:-$copy_ub_build/install/lib/meta_op.aiv.c310.bc}"
if [[ ! -f "$copy_ub_aicore_ll_module" && -f "$copy_ub_build/install/lib/meta_op.aic.c310.O2.bc" ]]; then
    copy_ub_aicore_ll_module="$copy_ub_build/install/lib/meta_op.aic.c310.O2.bc"
fi
if [[ ! -f "$copy_ub_aivector_ll_module" && -f "$copy_ub_build/install/lib/meta_op.aiv.c310.O2.bc" ]]; then
    copy_ub_aivector_ll_module="$copy_ub_build/install/lib/meta_op.aiv.c310.O2.bc"
fi
export PTOAS_AICORE_LL_MODULE="$copy_ub_aicore_ll_module"
export PTOAS_AIVECTOR_LL_MODULE="$copy_ub_aivector_ll_module"
export PYTHONNOUSERSITE=1
export TRITON_BISHENGIR_DISABLE_LIB_CALL_NOINLINE=1 TRITON_SIMULATOR_CLEAN_EXIT=1
export FALLBACK="${FALLBACK:-1}"
export TRITON_ALWAYS_COMPILE=1 TRITON_DEBUG=1 PYTHONUNBUFFERED=1
unset PYTHONPATH TRITON_ASCEND_ARCH TRITON_DISABLE_FFTS PYTEST_ADDOPTS
ulimit -Sn 65536
exec "$copy_ub_python" "${COPY_UB_RUNNER:-$copy_ub_tools/run_copy_ubuf_to_ubuf_2d_parallel.py}" "$@"
