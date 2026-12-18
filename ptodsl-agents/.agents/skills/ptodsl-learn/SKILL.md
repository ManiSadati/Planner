---
name: ptodsl-learn
description: Persist PTODSL-team user corrections, demonstrated failure/fix lessons, shared type/layout facts and per-instance validation state for future sessions.
---

# Persist a correction or verified lesson

Use this workflow when a user corrects an agent, a demonstrated failure is fixed,
a new type/transpose contract is established, or a meaningful handoff produces
durable knowledge. It is file-backed memory, not model training. Read
[memory/README.md](../../../memory/README.md) for storage/writer/status rules.

1. Identify the owning role and search its notes plus related instance/topic
   entries for the same issue. Separate user direction, technical fact and
   hypothesis. A user preference need not have a test; a technical assertion
   should cite source/revision or executed evidence.
2. Update memory/roles/<role>.md using the compact
   [lesson template](../../../templates/lesson.md): mistaken assumption,
   correction/reason, applicability, evidence and future prevention check.
   Correct or supersede conflicting advice instead of appending contradictions.
3. If other roles need the fact (new dtype, transpose, packing, ABI, environment),
   update the narrow shared topic or send the proposed update to its assigned
   writer/coordinator. Link it from the role note. Change skill/role instructions
   only if a reusable workflow correction warrants it; preserve unrelated scope.
4. Send instance status/evidence and task handoff to the single record owner.
   For solo work update those records directly. Include exact names/keys/routes,
   four revisions/dirty scope, command/environment, expected/observed counts,
   selected symbol, numerics, fallback and unrun gates. Do not turn historical
   or source-only observations into current passes.
5. Before the final report confirm edits landed and tell the user the relevant
   note paths. If memory is unwritable, report that limitation and provide the
   exact proposed entry; never claim the correction was saved.

Keep lessons narrow and searchable; compact duplicates and link shared facts.
Do not store raw transcripts, secrets, unverified guesses as rules, or expand
one instance-specific correction into a universal ban. Other agents' own notes
and shared records need coordinated ownership.

