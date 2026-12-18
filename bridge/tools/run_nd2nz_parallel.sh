#!/usr/bin/env bash
# Configure the same toolchain as npuir_sim_setup, without sourcing .bashrc.
set -e
nd2nz_tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
nd2nz_root=$(cd "${ASCEND_NPU_IR_ROOT:-$HOME/AscendNPU-IR}" && pwd)
export ASCEND_NPU_IR_ROOT="$nd2nz_root"
export CANN_ROOT="${CANN_ROOT:-/home/a84369921/Ascend/cann-9.1.0-beta.3}"
nd2nz_build="${ND2NZ_BUILD_DIR:-$nd2nz_root/build}"
nd2nz_ptoas_build="${ND2NZ_PTOAS_BUILD_DIR:-$nd2nz_root/build-ptoas}"
nd2nz_python="${ND2NZ_PYTHON:-$HOME/.venv/npuir-sim-3.6-bridge-support/bin/python}"
if [[ ! -x "$nd2nz_python" || ! -f "$CANN_ROOT/set_env.sh" ]]; then
    echo "Missing Python ($nd2nz_python) or CANN setup ($CANN_ROOT/set_env.sh)." >&2
    exit 2
fi
nd2nz_activate="$(dirname "$nd2nz_python")/activate"
if [[ -f "$nd2nz_activate" ]]; then
    source "$nd2nz_activate"
fi
source "$CANN_ROOT/set_env.sh"
export PYTHON_BIN="$nd2nz_python"
export TRITON_NPU_COMPILER_PATH="${ND2NZ_COMPILER_DIR:-$nd2nz_build/install/bin}"
export TRITON_PTOAS_PATH="${ND2NZ_PTOAS:-$nd2nz_ptoas_build/install/bin/ptoas}"
export PATH="$(dirname "$nd2nz_python"):$TRITON_NPU_COMPILER_PATH:$CANN_ROOT/tools/profiler/bin:$CANN_ROOT/tools/bisheng_compiler/bin:$CANN_ROOT/tools/bishengir/bin:$PATH"
nd2nz_mlir_dir=$(sed -n 's/^MLIR_DIR:[^=]*=//p' "$nd2nz_ptoas_build/CMakeCache.txt")
if [[ -d "$nd2nz_mlir_dir/../.." ]]; then
    export TRITON_PTOAS_LIBRARY_PATH="$(cd "$nd2nz_mlir_dir/../.." && pwd):$nd2nz_ptoas_build/lib"
    export LD_LIBRARY_PATH="$TRITON_PTOAS_LIBRARY_PATH:${LD_LIBRARY_PATH:-}"
fi
nd2nz_aicore_ll_module="${ND2NZ_AICORE_LL_MODULE:-$nd2nz_build/install/lib/meta_op.aic.c310.bc}"
nd2nz_aivector_ll_module="${ND2NZ_AIVECTOR_LL_MODULE:-$nd2nz_build/install/lib/meta_op.aiv.c310.bc}"
if [[ ! -f "$nd2nz_aicore_ll_module" && -f "$nd2nz_build/install/lib/meta_op.aic.c310.O2.bc" ]]; then
    nd2nz_aicore_ll_module="$nd2nz_build/install/lib/meta_op.aic.c310.O2.bc"
fi
if [[ ! -f "$nd2nz_aivector_ll_module" && -f "$nd2nz_build/install/lib/meta_op.aiv.c310.O2.bc" ]]; then
    nd2nz_aivector_ll_module="$nd2nz_build/install/lib/meta_op.aiv.c310.O2.bc"
fi
export PTOAS_AICORE_LL_MODULE="$nd2nz_aicore_ll_module"
export PTOAS_AIVECTOR_LL_MODULE="$nd2nz_aivector_ll_module"
export PYTHONNOUSERSITE=1
export TRITON_BISHENGIR_DISABLE_LIB_CALL_NOINLINE=1 TRITON_SIMULATOR_CLEAN_EXIT=1
export FALLBACK="${FALLBACK:-1}"
export TRITON_ALWAYS_COMPILE=1 TRITON_DEBUG=1 PYTHONUNBUFFERED=1
unset PYTHONPATH TRITON_ASCEND_ARCH TRITON_DISABLE_FFTS PYTEST_ADDOPTS
ulimit -Sn 65536
exec "$nd2nz_python" "$nd2nz_tools/run_nd2nz_parallel.py" "$@"
