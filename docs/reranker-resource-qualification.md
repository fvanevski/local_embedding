# Reranker resource lifecycle qualification and conditional host promotion

This is a single bounded implementation/host campaign. Central owns semantic fixes. Do not change the model, TEI, GPU, Python/ORT packages, CPU governor, swap, other services, authentication, or firmware. No GitHub merge/PR/issue creation, push, force, reset, clean, stash, deletion or unrelated cleanup. No model download. Local candidate activation is authorized only at the gates below; it is not a main merge or final Central acceptance.

## Identity and admission

Production checkout /workspace/models/local_embedding; service local_embedding.service; base 786b26d57852c69d77158180af991c7a08f7de45; branch fix/onnx-reranker-resource-lifecycle. Exact candidate SHA supplied in kickoff (not inferred from a branch). Host observed base blob de872e4c61acc0ec6bfd7858223b2554db605de9, PID 19406 at capture, 14.77 GiB SwapPss, mostly one anonymous region. Do not assume PID remains unchanged. Current pinned Jina model revision b8c14f4e723d9e0aab4732a7b7b93741eeeb77c2, CPUExecutionProvider, ORT 1.29.0, 16 threads, 4096 tokens, batch 8, 1 active/32 waiters, 90s queue/120s execution. Preserve config and other workloads.

Use Bash for multiline commands. Work from production checkout, verify actual remote origin is fvanevski/local_embedding; tracked clean at base, untracked .serena/ and mock_memory.json must survive untouched. Record original branch or detached state, HEAD/tree, source blob, unit identity and dependency versions. If tracked drift or source mismatch, no promotion; continue independently safe evidence. Capture current service PID, start, cwd, command (screened), cgroup, smaps_rollup, largest mappings, free/zram/swap/PSI, and allowlisted effective environment. Do not collect whole environment, secrets or private traffic. If currently busy, do not stop until service is quiescent and a maintenance window is available; no disruption to unrelated workloads.

Commands (candidate SHA from kickoff, bind literal):
```bash
PROD=/workspace/models/local_embedding
BASE=786b26d57852c69d77158180af991c7a08f7de45
BRANCH=fix/onnx-reranker-resource-lifecycle
cd "$PROD"
git remote get-url origin
git rev-parse HEAD HEAD^{tree}
git status --short
git hash-object local_embedding.py
git symbolic-ref --quiet --short HEAD || true
git fetch origin "refs/heads/$BRANCH"
test "$(git rev-parse FETCH_HEAD)" = "$TARGET"
git cat-file -t "$TARGET"
umask 077
ROOT="$(mktemp -d /tmp/local-embedding-qualification.XXXXXXXX)"
mkdir "$ROOT/evidence" "$ROOT/private"
git worktree add --detach "$ROOT/base" "$BASE"
git worktree add --detach "$ROOT/candidate" "$TARGET"
git -C "$ROOT/base" rev-parse HEAD HEAD^{tree}
git -C "$ROOT/candidate" rev-parse HEAD HEAD^{tree}
PY="$PROD/.venv/bin/python"
RUN="$ROOT/candidate/scripts/qualify_reranker.py"
E="$ROOT/evidence"
PID="$(systemctl --user show local_embedding.service -p MainPID --value)"
"$PY" "$RUN" config "$PID" > "$E/effective-config.json"
cat "/proc/$PID/smaps_rollup" > "$E/before-smaps.txt"
uv pip list --python "$PY" > "$E/runtime-packages.txt"
free -h > "$E/before-free.txt"
zramctl > "$E/before-zram.txt"
swapon --show > "$E/before-swap.txt"
```
Check source and config identity before any execution. Preserve original service state and private .env/unit backups under ROOT/private (not handback). No copying private files to git. Capture hashes before and after; existing config is retained unless arena=false wins and is needed; no duplicate env keys. Record all command exits; execute commands with Bash, no silent pipeline masking. If mktemp fails choose a fresh unique path only, never delete existing paths.

## Exact candidate tests (required, before downtime)

In candidate worktree, no production virtualenv changes:
```bash
cd "$ROOT/candidate"
"$PY" -m py_compile local_embedding.py test_local_embedding.py scripts/qualify_reranker.py
HOST=127.0.0.1 RERANKER_PROXY_MAX_CONCURRENCY=1 RERANKER_BACKEND=onnx \
  RERANKER_ONNX_PROVIDER=CPUExecutionProvider PYTHON_DOTENV_DISABLED=1 \
  UV_PROJECT_ENVIRONMENT="$ROOT/test-venv" \
  uv run --locked --python "$PY" --with pytest pytest -q > "$E/pytest.txt" 2>&1
```
Capture exit status separately; test failures are blockers, not authorization to edit tests or source. Ordinary path, permission, test environment corrections allowed if dependencies/lock and evidence remain faithful. Do not install into production env. If network/cache prevents the locked suite, stop promotion and report.

## Offline actual-model comparison (required)

Before stopping verify candidate tests pass, service quiescent, expected source unchanged, TEI stays active, original config recoverable. Stop only local_embedding.service for bounded maintenance; record exit and inactive/zero MainPID. Restore original service on any failure. The old process must not coexist with model comparisons. Check /proc/meminfo MemAvailable >= 10 GiB after stop; otherwise restore original and block. Each arm uses original Python and model cache, separate fresh process, CPU only, offline, zero cgroup swap, 8 GiB hard limit and 300s outer timeout. This is a safety envelope, not a production memory limit. Do not recreate the historical 15 GiB allocation. Do not run arms concurrently.

```bash
systemctl --user stop local_embedding.service
systemctl --user show local_embedding.service -p ActiveState -p MainPID
cd "$ROOT/candidate"
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 \
  /usr/bin/timeout --kill-after=10s 300s "$PY" "$RUN" benchmark \
  --source "$ROOT/base" --config "$E/effective-config.json" --mode baseline --arena true \
  > "$E/baseline.jsonl" 2> "$E/baseline.stderr"
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 \
  /usr/bin/timeout --kill-after=10s 300s "$PY" "$RUN" benchmark \
  --source "$ROOT/candidate" --config "$E/effective-config.json" --mode candidate --arena true \
  > "$E/candidate-arena-on.jsonl" 2> "$E/candidate-arena-on.stderr"
"$PY" "$RUN" compare --baseline "$E/baseline.jsonl" \
  --candidate "$E/candidate-arena-on.jsonl" > "$E/compare-on.json"
```

Run commands individually with exit receipts; if a scope cap cannot be proven by the runner, do not run uncapped. If baseline exits nonzero, preserve partial evidence; candidate bounded arm may still run if host safe, but no promotion without complete comparison. No retries after OOM/timeout except a purely mechanical invocation correction before native execution. Runner records fixed synthetic input hashes, exact source SHA256/model+tokenizer hashes/runtime, per-case scores/timing/footprint (PSS+SwapPss), sampled peak, idle footprint, scope memory peak/events. Source SHA256 must equal each worktree file; runtime/config/model identities must match. Comparison gate: all 12 cases, finite scores in [0,1], absolute score difference <=0.02, no reversal of baseline score separations >0.04, median latency <=1.5x for 1/8 or <=2x for 17/32 docs, every candidate execution <120s, repeated retained growth <=256 MiB, cgroup peak <=6 GiB, final idle footprint <=4 GiB, no scope limit/OOM events. These are prospective pragmatic qualification bounds, not universal model quality proof. Report whether measured peak/idle reduction >=20%; if not, correctness and safety may still pass, but historical allocation cause/remediation remains unproven. No witness-specific changes.

Arena-on is the default. Run one arena-off comparison only if arena-on fails a memory criterion or retains >2 GiB at idle, and its other criteria pass (or there is no non-memory failure). Same exact runner/config, replace --arena true with --arena false, filenames candidate-arena-off.jsonl/.stderr, compare-off.json. Select off only if it passes all gates AND on failed memory gate or off idle footprint is >=25% lower than on with median latency <=1.25x on in each case. Otherwise select on if it passes; if neither passes, restore baseline and return evidence. Never loosen thresholds or repeat to fish for favorable outcomes.

## Conditional promotion and rollback

Only when exact candidate, all tests, full model comparison and host prerequisites pass, promote the exact candidate on this host (no main merge). Retain original HEAD/branch, .env hash/private preimage, current unit/config unchanged. Check original tracked-clean status again. Switch production checkout to detached exact candidate, not force/reset:
```bash
cd "$PROD"
test "$(git rev-parse HEAD)" = "$BASE"
git diff --quiet && git diff --cached --quiet
git switch --detach "$TARGET"
test "$(git rev-parse HEAD)" = "$TARGET"
git hash-object local_embedding.py
```
If off selected, only append RERANKER_ONNX_CPU_MEM_ARENA=false to original .env after confirming key absent and preserving private backup; otherwise .env untouched. Do not change batch size, concurrency, model, unit, dependencies or unrelated config. Run systemctl --user start local_embedding.service; wait bounded up to 60s for healthy readiness (no repeated starts). Obtain fresh nonzero MainPID distinct from old; verify process cwd, argv, source SHA, effective allowlist, provider and selected arena. Run:
```bash
NEWPID="$(systemctl --user show local_embedding.service -p MainPID --value)"
"$PY" "$RUN" smoke "$NEWPID" > "$E/smoke.jsonl" 2> "$E/smoke.stderr"
"$PY" "$RUN" config "$NEWPID" > "$E/after-config.json"
cat "/proc/$NEWPID/smaps_rollup" > "$E/after-smaps.txt"
free -h > "$E/after-free.txt"
zramctl > "$E/after-zram.txt"
swapon --show > "$E/after-swap.txt"
systemctl --user show local_embedding.service -p ActiveState -p MainPID -p ExecMainStartTimestamp -p MemoryCurrent -p MemoryPeak -p MemorySwapCurrent
```
Required smoke: healthy TEI+ONNX, 1024-dimensional finite embedding, /v1 and /v2 rerank valid full index/sorted finite scores, explicit 413 for 513 docs. Preserve synthetic results and response hashes, no credentials or raw private queries. Confirm arena selected and baseline config unchanged except expressly selected knob/defaults. Verify service remains active, old process gone. If any failure or unsafe resource condition, stop candidate service, restore original .env only if modified using private backup, switch to original branch if it still points to base else detach base, verify exact base and start original once; record health/readback. Do not overwrite newer unrelated changes. If rollback fails stop and escalate with evidence. On all early failure paths after stop, restore baseline. No claim of long-term stability or historical leak fix from this bounded run. No change to BIOS or other services.

## Evidence and handback

Required private evidence (host-attested, not Central direct): identity.txt (base/candidate heads/trees/blob+SHA256, original branch, git status, old/new PID/start/cwd/unit state, command exits, pre/post config hashes); effective-config.json/after-config.json (allowlist only), before/after-smaps/free/zram/swap, runtime-packages.txt; pytest.txt + py_compile exit; baseline/candidate JSONL/stderr + exit/compare JSON, all attempted arms; smoke JSONL/stderr and exit, promotion/rollback receipt with source/process/config comparison. Required criteria: exact source and dependency identity → identity/config/runtime artifacts; deterministic correctness → tests; actual model/score/perf/memory → benchmark and comparison; activation → smoke and process/rollback receipt. Supporting: screen old largest mappings and host PSI/log errors. Omit nonexistent post-artifacts on nonpromotion with reason. Keep raw logs and backup privately outside evidence; screen all exported members, redact keys, private prompts, credentials, external endpoints, serials, etc. Preserve original receipts separately if redactions needed. Record SHA256+byte size of each member, criterion, provenance, source/runtime, omissions in manifest.json (exclude manifest itself from its own hashes); inventory equality and verify archive members. Package only screened regular files inside evidence (no symlinks, private backup, model/venv) into one rooted archive outside evidence:
```bash
ARCHIVE="$ROOT/local-embedding-resource-qualification.tar.gz"
tar -C "$ROOT" -czf "$ARCHIVE" evidence
tar -tzf "$ARCHIVE"
sha256sum "$ARCHIVE"
```
Verify tar paths and manifest coverage (including integrity metadata separately); external archive SHA256. Return archive path/digest, source SHA, evidence included/missing, all exits, PASS/FAIL/BLOCKED for static, model, promotion, rollback; actual active source after operation; private operator attachment only. EVIDENCE_PACKET_REQUIRED=yes; GITHUB_EVIDENCE_ROOT=none; GITHUB_EVIDENCE_COMMIT=none; EVIDENCE_ARCHIVE_REQUIRED=yes; PRIVATE_ARCHIVE_UPLOAD_REQUIRED=yes; TESTED_SOURCE_SHA=exact; EVIDENCE_REQUIRED_ARTIFACTS / EVIDENCE_INCLUDED_ARTIFACTS / EVIDENCE_MISSING_ARTIFACTS; report direct conversational handback and canonical friction ledger. Central adjudicates semantic acceptance and any merge. No evidence push or additional PR.

COMMAND_SHAPE_FRICTION:
  encountered: "no"
  events: []
  omitted_sensitive_values: "no"
COMMANDS_MATCH_HANDOFF: "yes"

If any material event, replace empty ledger using every field:
  scenario, requested_shape, effective_shape, rewrite_provenance (none|rtk_opencode_hook|shell_or_alias|other_harness_hook|unknown), event_kind (pre_execution_rejection|execution_failure|successful_recovery|guard_annotation|harness_rewrite|runtime_misbinding|interface_discovery|other), execution_effect (not_executed|executed_failed|executed_succeeded|recovered_after_retry|unknown), correction_or_annotation, replacement_shape, recipe_reference (SW-01 or none), resource_reference, contract_conflict (yes|no|uncertain), durable_gap_candidate (yes|no|uncertain). Preserve requested/effective commands, guard annotations and corrected shapes even if recovered. No raw credentials. Respect actual permissions; no guard bypass. Codex CLI or Antigravity ordinary build intent interchangeable if admitted; shell/tool failures may be recovered mechanically but no source or acceptance weakening. 
