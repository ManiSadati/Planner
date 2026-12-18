#!/usr/bin/env bash
set -e
load_tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export COPY_UB_RUNNER="$load_tools/run_load_gm_to_ubuf_parallel.py"
exec bash "$load_tools/run_copy_ubuf_to_ubuf_2d_parallel.sh" --rank 3 "$@"
