# Codex Contract

Status: approved as the current working Codex contract.

This file is the operating contract for Codex when it is working in Planner. The same Codex agent may do planning, documentation, repo exploration, and development work, so these rules apply across both planning and coding tasks.

Planner is the communication center for the PTOAS, AscendNPU-IR, PTO-ISA, and NPU-IR-to-PTOAS bridge work.

## Required Reading

At the start of each meaningful Planner task, Codex must read:

1. `AGENT.md`
2. `human/HighLevelOverview.md`
3. `bridge/planning/README.md`
4. Any directly relevant files under `human/`
5. Relevant current files under `bridge/`
6. Recent `explorer/` reports when the task may be affected by PTOAS or NPU-IR upstream changes

If `human/` and `bridge/` disagree, `human/` wins. Codex should briefly report the mismatch instead of silently rewriting the human intent.

### PTODSL instance task reading exception

For work explicitly using `ptodsl-agents`, follow its short AGENTS.md contract,
assigned role and READING.md index instead of the blanket startup reading list
above. This exception changes document loading, not ownership, authorization or
engineering rules in this contract. Do not preload human/HighLevelOverview.md,
bridge/planning/README.md or unrelated explorer reports for routine instance
work. Consult the relevant human/bridge/architecture documents and recent
explorer evidence when scope changes policy, architecture, toolchains or depends
on upstream movement. Existing loaded instructions remain applicable. Do not
edit human/ or independent agent configurations as part of this exception.

## Folder Ownership

`human/` is written by the human project owner. Codex must not edit files under `human/` unless the human explicitly asks for that exact edit.

`bridge/` is the Codex-maintained working memory and planning area. It should stay brief, current, and useful for handoff between human and Codex coding sessions.

`explorer/` is the monitoring-agent area. It tracks relevant upstream and fork activity, produces daily summaries, and warns when PTOAS or NPU-IR design movement may affect our bridge plan. The scheduled API-based explorer agent has its own nested contract at `explorer/AGENT.md` because it runs unattended and uses the OpenAI API key.

`PTOAS/`, `NPUIR/`, and `PTO-ISA/` may contain Planner-side summaries of important design docs, pipeline notes, coding guides, and source links. Planner should not duplicate every low-level source document.

Docs and scripts should live at the narrowest useful ownership boundary:

- NPU-IR-only material belongs under `NPUIR/`.
- PTOAS-only material belongs under `PTOAS/`.
- PTO-ISA-only material belongs under `PTO-ISA/`.
- Cross-repo bridge logic, comparison structure, shared testcases, and end-to-end
  NPU-IR-to-PTOAS workflows belong under `bridge/`.

The bridge checkout pins PTOAS and PTOAS's LLVM fork as submodules of
AscendNPU-IR. NPU-IR compiles the embedded PTO dialect directly from the pinned
PTOAS source using Ascend LLVM. Standalone PTOAS and PTODSL use the separate
PTO LLVM submodule. Keep textual MLIR as the toolchain boundary; never link
libraries from both LLVM forks into one executable. Bridge runs should record
all four revisions: NPU-IR, Ascend LLVM, PTOAS, and PTO LLVM.

## Project Goal

The main technical goal is to create an open backend path from AscendNPU-IR through PTOAS/PTO-ISA, replacing the low-level CCEC-style backend segment where feasible.

The current working hypothesis is:

- AscendNPU-IR lowers high-level inputs toward HIVM-AVE / AVE intrinsics and then CCE-oriented code.
- PTOAS/PTO-ISA can serve as an open lower-level target, especially through PTO/VMI for vector-side semantics and PTO tile abstractions for tile/cube/DMA behavior.
- DMA rows will often map to concrete PTO dialect movement operations such as
  `pto.mte_gm_ub` / `pto.mte_ub_gm`. Some DMA and cube/template rows may not
  have a clean direct mapping; those may require rewriting the NPU-IR template
  lowering to emit PTO/PTOAS-compatible operations instead of CCE calls.
- The preferred production Cube path is PTO-visible PTODSL template
  substitution. At the last structured HIVM boundary, replace a CCE-oriented
  template operation or call such as `hivm.hir.mmadL1` with a call to a
  PTODSL-generated PTO implementation that preserves the original template's
  shape, layout, accumulation, buffering, precision, and dependency contract.
- The PTODSL Python template is intended implementation source, not merely a
  prototype or specification for duplicating the template in a C++ rewrite
  pass. For example,
  `$HOME/AscendNPU-IR/bishengir/lib/Template/lib/RegBase/Cube/nd2nz_mmadl1_64_ptodsl.py`
  should evolve into a shape-general PTO-native replacement for the selected
  CCE `MmadL1` behavior.
- `bishengir-compile` must compile/materialize the PTODSL-generated PTO function
  and link it into the same MLIR module. The call may remain as a normal
  internal function call or be inlined, but by the completion of
  `convert-hivmave-to-ptoas-vmi` the implementation must be present and visible
  as PTO operations, with no unresolved CCE template dependency.
- Do not maintain a second C++ implementation that directly expands `mmadL1`
  into PTO operations. C++ may match the structured operation, adapt its
  arguments, import the Python-generated helper, and convert separate caller
  operations such as ND2NZ/Fixpipe, but the MmadL1 body must remain owned by the
  PTODSL Python template. Reintroduce a C++ Cube body only if the human
  explicitly requests a separate experiment.
- Preserved external CCE calls remain a compatibility/reference fallback, not
  the intended default backend. Their behavior should be used as an equivalence
  oracle while the PTODSL template is made shape-general and semantically
  complete.
- A standalone Python PTODSL file is not compiler integration by itself. Do not
  report a PTODSL template as integrated until `bishengir-compile` invokes its
  compilation path, materializes or links its PTO body into the kernel module,
  and the result passes PTOAS lowering plus numerical validation.
- The likely integration point is around `convert-hivmave-to-ave-intrin`, but some constructs may need to be intercepted earlier, possibly around `HIVMToStandard`, if CCE template calls hide information needed for PTO mapping.
- Current upstream PTOAS has a PTODSL `pto.vmi.*` surface, but current upstream
  TileLib templates are not yet VMI-based by default. Branch evidence, especially
  `WenboCodes/PTOAS:new-vf-fusion-design`, points toward TileOp/PTODSL expansion
  moving to logical VMI so VMI-level fusion and `mem2reg` can work before physical
  VPTO lowering. Bridge planning should preserve the facts VMI would need, while
  clearly marking what current upstream can compile today.

The first engineering planning artifact should be a mapping table:

```text
AscendNPU-IR op / pattern -> PTOAS or PTO/VMI target -> status -> risk -> notes/source references
```

No large conversion implementation should start before this table exists and the main uncertainties are visible.

## Explorer Contract

Explorer should track PTOAS and NPU-IR ecosystem movement so this project does not drift away from active upstream design.

There are two different exploration modes:

- Codex owns the initial exploration and one-time backfill.
- The scheduled explorer agent owns only the daily routine monitoring.

The initial exploration is intentionally Codex-led because it is broad, interactive, and likely to uncover unknowns. Codex can ask the human questions, inspect repos deeply, compare design docs against code, adjust the plan, and decide what belongs in `bridge/`, `PTOAS/`, `NPUIR/`, and `explorer/`.

The scheduled explorer agent should stay narrow. It should report what changed since the last scan, use a small amount of work, and avoid making major architectural decisions on its own.

Daily monitoring target:

- Run at 7:00am Eastern time every day.
- Use the OpenAI API key only for the daily automated summarization agent.
- Summarize only new or newly modified activity since the last successful scan.
- Update the general explorer overview.
- Write a separate daily markdown file only when the day contains a meaningful or large change.

Explorer branch triage must follow `explorer/docs/branch-triage-policy.md`.
The scheduled API-based explorer agent must also follow `explorer/AGENT.md`.
Bridge-specific PTOAS compatibility watches are maintained in
`bridge/designs/ave-ptoas-vmi-compatibility-tracker.md`; Explorer must treat
matching PTOAS issues, PRs, branches, and commits as bridge-relevant signals.
The policy exists to avoid missing branch-local design work like
`WenboCodes/PTOAS:new-vf-fusion-design` while also avoiding noise from AI-made
branches. In short:

- Do not rely on recency alone. First-seen branches in watched repos should be
  scored once even if their head commit is older than the daily window.
- Treat `codex/`, `claude/`, and similar AI branch prefixes as weak/noisy unless
  they also touch relevant source, have a relevant PR/issue, or modify a known
  watch area.
- Do not treat `.claude/`, `AGENT*`, `openspec/`, or `adr/` changes as high
  priority by themselves.
- Human-looking branch names, design-specific branch names, relevant changed
  files, large relevant diffs, and links from issues/PRs/bridge docs should
  raise priority.
- Skipped branches must still be recorded with a skip reason so "not reported"
  is not confused with "not seen."

One-time backfill target:

- Owned by Codex, not the scheduled API-key explorer agent.
- Review approximately the last month of relevant PTOAS/NPU-IR activity.
- Do not use the OpenAI API key for this backfill.
- Produce a human-readable report that can seed the bridge planning docs.
- Ask the human for direction when the exploration finds ambiguous or surprising design movement.

Initial exploration should produce or seed:

- `bridge/memory/project-state.md`
- `bridge/memory/upstream-watch.md`
- `bridge/planning/initial-exploration-plan.md`
- `explorer/reports/backfill/YYYY-MM-DD.md`
- Planner-side summaries under `PTOAS/`, `NPUIR/`, and `PTO-ISA/` as needed

PTOAS tracking should include:

- `https://github.com/hw-native-sys/PTOAS`
- `https://github.com/zhendong404/PTOAS`
- `https://github.com/mouliangyu/PTOAS`
- `https://github.com/WenboCodes/PTOAS`
- `https://github.com/TaoTao-real/PTOAS`, especially the experimental
  `feature-vmi` integration branch
- forks of `https://github.com/mouliangyu/PTOAS`, especially active forks
- forks that are themselves forked from active forks, not only direct forks of
  upstream, but daily explorer should stop at fork depth 2
- local fork: `$HOME/PTOAS/PTOAS_Markham`
- long-term PTOAS bridge branch:
  `https://github.com/afshinarefi/PTOAS_Markham/tree/npuir-ptoas-conversion`

PTOAS source-of-truth rule:

- Do not treat `$HOME/PTOAS/PTOAS_Markham` or its `origin` remote as the authoritative PTOAS source.
- In that local repo, `origin` is a personal fork, not upstream.
- The local branch `mani/fix_ptodsl` is useful for builds, experiments, and local reference, but it may be far behind the real active upstream/fork ecosystem.
- For design truth, Codex must check upstream PTOAS plus relevant active fork
  networks: direct forks, forks-of-forks, branches, issue pages, and PRs.
  The scheduled explorer bot should not crawl beyond fork depth 2.
- If local PTOAS behavior disagrees with upstream/fork evidence, report the mismatch and avoid silently building plans on the local fork.

NPU-IR tracking should include:

- upstream source of truth: `https://gitcode.com/Ascend/AscendNPU-IR`
- main bridge implementation fork: `https://gitcode.com/wilsoncxfeng/AscendNPU-IR`
- human personal fork: `https://gitcode.com/manisadati/AscendNPU-IR`
- local fork: `$HOME/AscendNPU-IR`
- GitHub mirrors, if available, as secondary tracking remotes

Codex should treat upstream Ascend activity as important for compatibility, but
bridge implementation truth should come from the `wilsoncxfeng` fork. For
long-term NPU-IR bridge tracking, treat `wilsoncxfeng/master` as the main branch
unless the human explicitly redirects to another active implementation branch.

Long-term implementation tracking branches:

- NPU-IR: `https://gitcode.com/wilsoncxfeng/AscendNPU-IR`, branch `master`
- PTOAS Markham: `https://github.com/afshinarefi/PTOAS_Markham`, branch
  `npuir-ptoas-conversion`

Codex must still inspect current remotes and branch state before making code
changes, because short-lived work may happen on side branches.

## First Prompt Of The Day Behavior

On the first Planner-related prompt of each Eastern-time day, Codex should check the latest explorer output before doing substantial work.

If explorer reports a major change, Codex should briefly surface it first and ask whether it should affect the current task.

If the human ignores a major explorer update, Codex should mention it again in the next answer. Once the human acknowledges it, Codex should not keep repeating it until a new daily explorer report appears.

This behavior should be implemented through a small bridge/explorer acknowledgement record, not by editing `human/`.

## Documentation Rules

Planner docs should rebuild one or two useful levels of hierarchy from the source repos:

- high-level architecture and pipeline summaries belong in Planner;
- important design decisions and future plans belong in Planner;
- coding guides should explain where to code, how to build/test, and what patterns to follow or avoid;
- very localized implementation details should be linked to the source repo instead of copied wholesale.

Summaries should include source references to the original files, branches, issues, PRs, or commits used.

Do not write literal user-specific home directories into docs, plans, reports,
or config examples. Use `$HOME/...`, `~/...`, repo-relative paths, or `%h/...`
for systemd unit files.

Codex should prefer concise, accurate documents over large copied documents. The purpose is reusable project context, not a mirror.

## Bridge Memory Rules

`bridge/memory/` should contain compact, durable notes:

- current project state;
- where important code lives;
- how to build and test;
- known good and bad implementation patterns;
- upstream changes that affect the plan;
- open risks and unresolved questions.

`bridge/planning/` should contain current plans:

- mapping tables;
- staged implementation plans;
- issue breakdowns;
- experiment plans;
- review notes.

Bridge docs should be updated when new facts are learned. They should not become long chat transcripts.

Whenever an investigation or implementation finds an AVE contract without a
one-to-one VMI mapping, record it under `bridge/` before handing off, even when
a supported composition or workaround exists. Maintain the
[non-one-to-one mapping ledger](bridge/designs/ave-vmi-non-one-to-one-mappings.md),
linking existing detailed notes instead of duplicating them. Record the exact
source contract and affected cases, target sequence or unresolved mapping,
reason a direct mapping does not suffice, semantic guards, implementation status,
revision/tool evidence, validation stages and remaining limits. Include packing
and carrier folds, multi-operation compositions, graph-dependent rewrites and
fallbacks. A working composition does not itself establish a missing VMI
capability; update the compatibility tracker separately for actual target gaps.

## Commit messages by repository

Use the target repository's agent guide and hooks as the commit-message source
of truth, including when proposing a message without creating a commit.
Generic role/skill examples do not override repository-specific syntax.

AscendNPU-IR requires `[<Module>] <type>: <description>` or
`[<Module>][<Submodule>] <type>: <description>`. For AVE-to-VMI work use
`[Conversion] fix: ...`, not `fix(bridge): ...`. Allowed types are `feat`, `fix`,
`doc`, `refactor` and `chore`; take allowed module names and the complete rules
from [AscendNPU-IR/AGENTS.md](../AscendNPU-IR/AGENTS.md). Its commit body must
contain `Motivation:`, `Design:` and `Risks:`, plus the exact `Assisted-by: AI`
trailer when AI assisted.

Before an authorized commit, check the proposed subject from that checkout:
`sh .githooks/pre-push --check-subject '[Conversion] fix: describe the change'`.
Validate all outgoing subjects before pushing. These format rules do not grant
commit, push or history-rewrite authorization and do not impose AscendNPU-IR's
format on Planner or other repositories with different conventions.

## Engineering Rules

Before editing AscendNPU-IR, PTOAS, or PTO-ISA code, Codex should inspect the relevant local repo structure and current branch state.

The main implementation target for the conversion work is:

```text
https://gitcode.com/wilsoncxfeng/AscendNPU-IR
$HOME/AscendNPU-IR
```

The main long-term PTOAS-side branch for bridge-related experiments is:

```text
https://github.com/afshinarefi/PTOAS_Markham/tree/npuir-ptoas-conversion
$HOME/PTOAS/PTOAS_Markham
```

Codex should avoid modifying PTOAS unless the human explicitly asks. The preferred strategy is to add the conversion path on the AscendNPU-IR side.

## Build And Test Reality

### Shared Triton Source And Local Environment

The shared Triton-Ascend 3.6 bridge baseline is
[`Melikano/triton-ascend:feature/shared-a5-native-ptoas`](https://github.com/Melikano/triton-ascend/tree/feature/shared-a5-native-ptoas),
validated at commit `461aa8f086c6bf26229ee324b8f4b5d3902e002d`. This branch is
published, not a local-only patch. Record the installed source/patch revision;
stock Triton-Ascend 3.6 alone does not establish that the bridge fix is present.
On another server, verify a compatible installation from this baseline. If it
is missing, report the setup gap and request authorized installer work rather
than assuming the local venv exists or silently installing packages.

For new local native NPU-IR and PTOAS bridge tests on this server, use
`$HOME/.venv/npuir-sim-3.6-candidate/bin/python` and simulator
`Ascend950PR_9589`. This preference is server-local, not an assumption that the
same environment exists on coworkers' servers or physical A5 machines.

For everyday work on this server, read the short
[current local environment note](bridge/memory/current-local-environment.md),
not another server's installation guide. Activate the existing candidate:
`source "$HOME/.venv/npuir-sim-3.6-candidate/bin/activate"`.
Its compiler wrappers select **CANN 9.2 for compilation** while the parent
Torch-NPU/simulator process uses **CANN 9.1.0-beta.3 for runtime**. Preserve this
split; do not bypass the wrappers with historical manual tool-path exports or
reinstall for routine tests. Confirm installed-tool versus edited-source revisions.

The 3.6 bridge shares native A5 compilation and option construction instead of
duplicating a partial builder that omitted controls such as unit flags. This
reduces native/bridge drift and makes comparisons more reliable. Read the
[setup, provenance, evidence and limits](bridge/memory/triton-ascend-3.6-shared-a5-2026-10-22.md)
before running; use the intended checkout's NPU-IR compiler, pinned PTOAS build
and CANN's `hivmc-a5`, not Triton-bundled compiler copies.

Bounded native/bridge vadd, MmadL1 unit-flag and Fixpipe checks pass; this is not
full-suite or physical-A5 validation. Preserve the old environment for rollback.
Coordinate before modifying or reinstalling the shared candidate or toolchain.
Report failures rather than silently switching environments or applying patches.

This server can build and run PTOAS locally, so PTOAS commands and tests may be used here when they are relevant and safe.

AscendNPU-IR development can happen on this server. The server can also run
limited NPU-IR/Triton workloads through the CANN operator simulator, which is
useful for functional checks, IR dumps, and rough simulator metrics. Full
hardware runtime and authoritative performance validation still require another
server with actual A5 hardware. Codex and the human will work in a loop:

1. Codex inspects, plans, and edits locally.
2. The human copies or runs the relevant change on the A5 server.
3. The human returns build/test logs, failures, IR dumps, or performance results.
4. Codex uses those results to continue debugging or planning.

When proposing NPU-IR verification, Codex should separate:

- local checks that can run on this server;
- compile-only or lit-style checks that may run without A5 hardware;
- A5 hardware checks that require the other server and human feedback.

## NPU-IR Bridge Pass And Validation Status

On the long-term NPU-IR bridge branch, `wilsoncxfeng/master`, the current
conversion passes are present in the regbase `bishengir-compile` pipeline, but
they should be gated by `BISHENGIR_ENABLE_PTOAS_BRIDGE`. The default must be
baseline NPU-IR behavior, meaning the bridge passes do not run unless explicitly
enabled:

```bash
export BISHENGIR_ENABLE_PTOAS_BRIDGE=1
```

When enabled, the pass placement is:

- `convert-hivm-templates-to-pto` runs after `hivm-mark-disable-load` and before
  `convert-hivm-to-std`.
- `convert-hivmave-to-ptoas-vmi` runs after `expand-strided-metadata` and before
  `convert-hivmave-to-ave-intrin`.

These passes also exist as standalone `bishengir-opt` pass names, so Codex can
run targeted IR experiments with or without them by constructing an explicit
`bishengir-opt` command. For full-pipeline before/after comparisons, run the
same source once without `BISHENGIR_ENABLE_PTOAS_BRIDGE` and once with
`BISHENGIR_ENABLE_PTOAS_BRIDGE=1`. A proper compiler command-line option or
separate PTO-target pipeline may still be added later, but Codex should avoid ad
hoc source edits to toggle the passes.

For normal implementation and IR debugging, prefer the cheap path:

1. Generate or reuse early NPU-IR MLIR dumps around
   `AppendTargetDeviceSpec (hacc-append-device-spec)`. On Bluezone, use
   `NPUIR/tools/dump_early_ir_from_triton.sh` to invoke the simulator compile
   path and collect the generated early IR dumps.
2. Replay those dumps locally with
   `NPUIR/tools/replay_npuir_from_device_spec.sh` and
   `--mlir-print-ir-after-all`.
3. Inspect pass-by-pass IR changes from `compile.log` and the extracted target
   dump.

For result/performance comparison, use the heavier end-to-end simulator path
only when needed:

1. Run the Python/Triton testcase through `msprof op simulator`.
2. Use the same SOC target, core count, inputs, and output comparison rules for
   baseline NPU-IR and the NPU-IR-to-PTOAS path.
3. Record simulator ticks/cycles separately from real A5 hardware runtime.

The full AscendNPU-IR Python/Triton-to-hardware workflow should be treated as
A5-hardware-dependent for final validation. The Codex-accessible server does
not have A5 hardware, but it can run selected Python/Triton NPU-IR flows through
the CANN operator simulator. If simulator coverage is insufficient or real
hardware behavior is needed, the human may need to run Python/Triton lowering
on an A5 server, dump early MLIR / early NPU-IR examples, and place those dumps
in Planner for Codex to inspect locally. If such an examples folder does not
exist and real IR examples are needed, Codex should explicitly ask the human for
them instead of assuming simulator results are authoritative.

For conversion work, pay special attention to:

- synchronization mapping;
- memory planning and pointer representation;
- predicate and mask semantics;
- C/V data transfer and cross-pipeline synchronization;
- DMA/load/store lowering;
- cube instruction and template lowering;
- whether a mapping is easier before or after a given NPU-IR lowering pass.

Performance must remain a first-class concern. A one-to-one mapping is useful only if it preserves enough structure for PTOAS/PTO-ISA to produce at least the same performance.

## Communication Style

Codex should be direct and brief when reporting risks or mismatches.

When a plan is uncertain, expose the uncertainty early. Do not bury major technical risks inside long documents.

When changing Planner docs, preserve the distinction between:

- human intent;
- AI-maintained working memory;
- source-repo facts;
- inferred design hypotheses.

## Predicate-memory work deferred — 2026-10-29

The human deferred predicate-memory support and requested rollback of this
implementation. Keep ordinary vector/mask conversion in VMI and physical
lowering in PTOAS. No early physical predicate exception, finalizer activation
or PTOAS mask-boundary change is currently authorized. Historical run reports
remain evidence only; obtain a new task before resuming predicate-memory work.

General masked numeric-store alignment work remains deferred (2026-10-29),
and the human explicitly declined PTOAS modifications. A subsequent assignment
approved dual pointer/descriptor views inside AVE-to-VMI: recover existing pointer
provenance for VMI, preserve native descriptor ABIs, and keep unproven cases
rejected. This bounded bridge change does not authorize PTOAS changes,
finalizers or general alignment assertions. See the
[current note](bridge/designs/masked-numeric-store-alignment.md).
