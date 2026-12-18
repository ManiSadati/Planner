#!/usr/bin/env bash
# Configure the same toolchain as npuir_sim_setup, without sourcing .bashrc.
set -e
i64_family="$1"
shift
case "$i64_family" in
    arithmetic|conversion|dma|reduction) ;;
    *) echo "Unknown I64 test family: $i64_family" >&2; exit 2 ;;
esac
i64_tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
i64_root=$(cd "${ASCEND_NPU_IR_ROOT:-$HOME/AscendNPU-IR}" && pwd)
export ASCEND_NPU_IR_ROOT="$i64_root"
export CANN_ROOT="${CANN_ROOT:-/home/a84369921/Ascend/cann-9.1.0-beta.3}"
i64_build="${I64_BUILD_DIR:-${I64_ARITH_BUILD_DIR:-$i64_root/build-selected-template-commits}}"
i64_ptoas_build="${I64_PTOAS_BUILD_DIR:-${I64_ARITH_PTOAS_BUILD_DIR:-$i64_root/build-ptoas-selected}}"
i64_python="${I64_PYTHON:-${I64_ARITH_PYTHON:-$HOME/.venv/npuir-sim-3.6-bridge-support/bin/python}}"
if [[ ! -x "$i64_python" || ! -f "$CANN_ROOT/set_env.sh" ]]; then
    echo "Missing Python ($i64_python) or CANN setup ($CANN_ROOT/set_env.sh)." >&2
    exit 2
fi
i64_activate="$(dirname "$i64_python")/activate"
if [[ -f "$i64_activate" ]]; then
    source "$i64_activate"
fi
source "$CANN_ROOT/set_env.sh"
export PYTHON_BIN="$i64_python"
export TRITON_NPU_COMPILER_PATH="${I64_COMPILER_DIR:-${I64_ARITH_COMPILER_DIR:-$HOME/tmp/npuir-selected-cann92}}"
export TRITON_PTOAS_PATH="${I64_PTOAS:-${I64_ARITH_PTOAS:-$HOME/tmp/npuir-selected-cann92/ptoas}}"
export PATH="$(dirname "$i64_python"):$TRITON_NPU_COMPILER_PATH:$CANN_ROOT/tools/profiler/bin:$CANN_ROOT/tools/bisheng_compiler/bin:$CANN_ROOT/tools/bishengir/bin:$PATH"
i64_mlir_dir=$(sed -n 's/^MLIR_DIR:[^=]*=//p' "$i64_ptoas_build/CMakeCache.txt")
if [[ -d "$i64_mlir_dir/../.." ]]; then
    export TRITON_PTOAS_LIBRARY_PATH="$(cd "$i64_mlir_dir/../.." && pwd):$i64_ptoas_build/lib"
    export LD_LIBRARY_PATH="$TRITON_PTOAS_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
fi
i64_aicore_ll_module="${I64_AICORE_LL_MODULE:-${I64_ARITH_AICORE_LL_MODULE:-$i64_build/install/lib/meta_op.aic.c310.bc}}"
i64_aivector_ll_module="${I64_AIVECTOR_LL_MODULE:-${I64_ARITH_AIVECTOR_LL_MODULE:-$i64_build/install/lib/meta_op.aiv.c310.bc}}"
if [[ ! -f "$i64_aicore_ll_module" && -f "$i64_build/install/lib/meta_op.aic.c310.O2.bc" ]]; then
    i64_aicore_ll_module="$i64_build/install/lib/meta_op.aic.c310.O2.bc"
fi
if [[ ! -f "$i64_aivector_ll_module" && -f "$i64_build/install/lib/meta_op.aiv.c310.O2.bc" ]]; then
    i64_aivector_ll_module="$i64_build/install/lib/meta_op.aiv.c310.O2.bc"
fi
export PTOAS_AICORE_LL_MODULE="$i64_aicore_ll_module"
export PTOAS_AIVECTOR_LL_MODULE="$i64_aivector_ll_module"
export PYTHONNOUSERSITE=1
export TRITON_BISHENGIR_DISABLE_LIB_CALL_NOINLINE=1 TRITON_SIMULATOR_CLEAN_EXIT=1
export FALLBACK="${FALLBACK:-1}"
export TRITON_ALWAYS_COMPILE=1 TRITON_DEBUG=1 PYTHONUNBUFFERED=1
unset PYTHONPATH TRITON_ASCEND_ARCH TRITON_DISABLE_FFTS PYTEST_ADDOPTS
ulimit -Sn 65536
exec "$i64_python" "$i64_tools/run_${i64_family}_i64_parallel.py" "$@"
