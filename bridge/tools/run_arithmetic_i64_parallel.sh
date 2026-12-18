#!/usr/bin/env bash
# Run the arithmetic I64 family using the shared toolchain setup.
set -e
i64_entry_tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$i64_entry_tools/run_i64_parallel.sh" arithmetic "$@"
