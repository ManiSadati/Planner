# Conversion coverage

Read the closest current `.mlir` file in full before editing. Useful examples:

- `mmadl1-specializations-ptodsl.mlir`: concise typed/suffix dispatch checks.
- `mmadl1-fp8-ta-ptodsl.mlir`, `mmadl1-transpose-a-ptodsl.mlir`: imported body,
  physical descriptors, transfer controls, event/init/accumulate behavior.
- `cube-tail-descriptor-strides-ptodsl.mlir`, `nd2nz-fp8-e4m3-ptodsl.mlir`:
  effective offsets, parent pitch, narrow/dynamic columns, unsupported fallback.
- `mmadl1-selected-template-failure-ptodsl.mlir`,
  `native-call-resolver-abi-error.mlir`: invalid selected contract/ABI diagnostics.
- `mmadl1-native-fallback-ptodsl.mlir`: genuinely absent resource fallback;
  inspect its current instance, since previously absent TA resources now exist.
- `preflight-pointer-cast-cube-fp8.mlir` in `HIVMAVEToPTOASVMI`: pointer legality.

Use the file's `RUN:` commands and build-tree lit configuration, not a guessed
bare pass. PTODSL mode currently uses
`--convert-hivm-templates-to-pto='use-ptodsl-template=true'`; resolver coverage
can also require `--convert-hivm-to-std --resolve-hivm-ptodsl-template-calls`.
Verify current flags. Preserve the A5 module target and structured op attributes,
spaces/ranks, actual dimensions, init and sync operands.

Anchor checks to functions (`CHECK-LABEL`) and exact names, validate the imported
definition/instantiation/body, and prove removal of the targeted structured/native
operation in the relevant region. Scope `CHECK-NOT` between meaningful anchors;
an unbounded negative may accidentally inspect another testcase. Use captures
for SSA operands; avoid generated SSA numbers or unrelated formatting checks.
Distinct actual/physical dimensions and nonzero offsets expose hidden layout
assumptions. Add only the new semantic coverage; reuse generic negative tests.

Record the pre-change failure when useful. Missing tools or missing installed
resources are environment failures, not proof a regression test is meaningful.
Run one file first, then affected directories for shared changes. Follow
[build-run.md](build-run.md) for compiler/resource freshness and commands.
Lit PASS proves only the checked compiler behavior, not runtime numerics.

## Unit-flag regression expectations (2026-10-26)

Current migrated MmadL1 signatures end `%arg37: i64, %arg38: i8)` and carry
`pto.ptodsl.unit_flag`. Attribute checks must follow printed attribute order
(instantiation/source before unit_flag). Preserve checks of incoming 0/2/3
mapping and both producer modes. MAD printers can place an operandSegmentSizes
attribute dictionary after disable_gemv / tf32_mode; permit that dictionary
before the colon instead of removing semantic checks. Six fixtures were updated
and the directory passed 37/37 on October 26. This is dated compiler evidence,
not simulator/hardware proof. See [handoff](../memory/tasks/2026-10-26-unit-flags.md).
