---
name: ptodsl-build
description: Build or refresh the existing AscendNPU-IR/PTOAS tools and PTODSL resource prefixes needed by focused generation, conversion or runtime tests.
---

# Build and refresh the tested toolchain

Use [build-run.md](../../../references/build-run.md) for concrete commands and
read the current task's build/install ownership. This workflow is shared by
both test roles, generation, integration and coordinator.

Resolve checkout/build/prefix from assignment or verified defaults. Inspect
branch, four revisions, dirty diffs, CMake cache source/install prefix and actual
tool paths. Before mutation ensure no other worker owns or is changing that
shared build/install prefix. If executing alone, take ownership in the task.

Build only required configured targets, typically bishengir-opt and
bishengir-compile, with bounded parallelism. Allow ordinary CMake resource
regeneration; explicitly regenerate only the existing configuration if needed.
Refresh bishengir-publish-products when tests actually use the install prefix.
New registry entries require rebuilding compiled code as well as copying MLIR.

Verify target source/build/install resources and running compiler agree.
Generation uses matching pinned PTOAS bindings/Python ABI; runtime uses the
verified shared A5 Triton/CANN environment. Rebuild PTOAS only when its changed
frontend/bindings/backend requires it. Do not mix the two LLVM forks in one
executable or change pins/install packages just to avoid diagnosing a mismatch.

Use focused checks appropriate to the task. For runtime, follow the native-first
two-flow procedure and private output paths, then verify complete numerical and
selection/body evidence. Respect session escalation for filesystem/socket/build
restrictions; report a failed attempt accurately rather than swapping tools.

Return exact build/install commands, executable/resource prefix, revisions and
dirty scope, observed result/log path, ownership release and any unverified
gate. Rebuild after relevant changes, not merely because an old note says so.

