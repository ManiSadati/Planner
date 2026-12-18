---
name: ptodsl-runtime-tests
description: Build or extend native-instance Triton/pytest testcases and run equivalent native/PTODSL numerical cases with exact target selection and reproducible evidence.
---

# Validate numerical testcases

Read [runtime-tests.md](../../../references/runtime-tests.md) for current fixture,
filter, oracle, matrix and evidence conventions; use
[build-run.md](../../../references/build-run.md) only when preparing commands.
Search runtime role notes for matching cases/errors and inspect current shared utils/shape-selection code before assuming
expected counts or fallback behavior.

Extend the closest module with explicit native-symbol IDs and semantic shapes.
Preserve independent CPU references, seeded identical data/configs, datatype
quantization/precision and established justified tolerances. Put shared compiler
discovery/selection logic in the assigned utility, not copied into each test.

Use [ptodsl-build](../ptodsl-build/SKILL.md) to refresh tools/resources when
necessary. Verify environment provenance; report setup gaps without reinstalling
shared packages. Assign a single owner for shared builds/installs and utilities.

Collect pytest cases before execution; script-only filters do not trim pytest.
Run native first, inspect selection/numerics, then the same bridge cases with
fresh private cache/evidence/profile paths. Start with bounded smoke; run the
full target matrix only within the task. Require complete unique PASS case sets,
exact target selection and body evidence. List surrounding native fallback and
strict-mode limits. Treat native failures and simulator noncompletion separately.

Send per-gate evidence to the coordinator and apply
[ptodsl-learn](../ptodsl-learn/SKILL.md). Save reproducible commands and actual
counts, never infer hardware/performance results from simulator passes.

