# I64 handoff — superseded by current topic

Updated 2026-11-23. Read [current I64 contract and evidence](../topics/i64.md).
The previous chronological handoff mixed obsolete ABI-1/VMI/early-expansion
experiments, removed vneg, and old runtime paths with later directions. Those
are not implementation instructions. The current topic consolidates actionable
facts and remaining gates; source/git history and saved run artifacts retain
technical evidence. This record is kept to preserve incoming links.

User priorities: minimal upstream changes; imitate existing Cube/vector file
structure and function organization; reuse shared importers/utilities; preserve
native fallback without changing native CCE or PTOAS. The latest generator
refactor matches Cube's metadata and make_module callback structure. Source
syntax/metadata checked only; regenerate all eleven resources into scratch and
compare before treating output as unchanged. No build/install/runtime execution
was performed for that refactor.
