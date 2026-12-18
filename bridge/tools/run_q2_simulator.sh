#!/usr/bin/env bash
# Run Q2 kernels/tests with the local CANN A5 operator simulator.
set -euo pipefail
Q2_SIM_TOOL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$Q2_SIM_TOOL_DIR/../../NPUIR/tools/source_npuir_simulator_env.sh"
export Q2_ROOT="${Q2_ROOT:-$HOME/Q2TritonKernel}"
export PYTHONPATH="$Q2_ROOT/src/kernels:$Q2_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export BISHENG_INSTALL_PATH="$CANN_ROOT/tools/bishengir/bin"
export OUT="${Q2_SIM_OUTPUT:-$HOME/tmp/q2-simulator/$(date -u +%Y%m%dT%H%M%SZ)-$$}"
mkdir -p "$OUT"/{cache,dump,logs,profile}
chmod 700 "$OUT" "$OUT"/{cache,dump,logs,profile}
export TRITON_CACHE_DIR="$OUT/cache"
export TRITON_DUMP_DIR="$OUT/dump"
export ASCEND_PROCESS_LOG_PATH="$OUT/logs"
echo "Simulator output: $OUT"
# msprof selects simulated kernels by symbol; * includes helper kernels as well.
set +e
msprof op simulator --kernel-name='*' \
  --soc-version=Ascend950PR_9589 --core-id=0 --output="$OUT/profile" \
  python3 "$Q2_SIM_TOOL_DIR/run_q2_simulator.py" "$@" 2>&1 | tee "$OUT/run.log"
profiler_status=${PIPESTATUS[0]}
set -e
# msprof may return zero even when its child fails or never starts.
if [[ ! -f "$OUT/test-exit-code" ]]; then
  echo "Simulator did not finish the Python test; inspect output above and $OUT" >&2
  exit 1
fi
test_status="$(cat "$OUT/test-exit-code")"
if [[ "$test_status" != 0 ]]; then exit "$test_status"; fi
exit "$profiler_status"
