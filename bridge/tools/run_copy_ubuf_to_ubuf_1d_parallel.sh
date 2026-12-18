#!/usr/bin/env bash
# Reuse the copy toolchain setup and parallel pytest runner for rank one.
set -e
copy_tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$copy_tools/run_copy_ubuf_to_ubuf_2d_parallel.sh" --rank 1 "$@"
