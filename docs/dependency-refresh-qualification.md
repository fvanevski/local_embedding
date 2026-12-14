# Dependency-only qualification and promotion

This continuation preserves the accepted batched application at ec1412b382a4d6e788085c57e19cd136650e1275 (application blob a7f58c80a198e562040ba45ec8429758598f5268). It supersedes the prior qualification document only for dependency resolution, comparison and activation. Do not rerun the original unbatched baseline. No source/model/tokenizer/config/API changes, no TEI/GPU/OS/toolchain upgrades, no unrelated service changes. Central owns semantic changes. No PR or merge. Exact staged instruction commit supplied by kickoff; production is still the accepted head until new qualification passes.

## 1. Identity, resolution and audit

Use Bash; if current Codex hook requires RTK prefix, submit ordinary raw commands through `rtk proxy <command> <args>` from the first command, including reads; use `rtk proxy bash -c '...'` only when current guard admits compound shape. No bypass. Record actual shapes and exits; preserve mixed logs. Verify origin, exact production HEAD/tree/blob, tracked cleanliness, current remote working branch, unit, current PID/start/cwd, active runtime and package list, Python executable/version and uv version. Preserve .env/unit hashes, untracked files, active venv and prior private qualification archive. Do not export secrets. If tracked or runtime drift invalidates acceptance, stop promotion and report.

```bash
PROD=/workspace/models/local_embedding
OLD=ec1412b382a4d6e788085c57e19cd136650e1275
BRANCH=fix/onnx-reranker-resource-lifecycle
cd "$PROD"
git fetch --no-tags origin "refs/heads/$BRANCH"
test "$(git rev-parse FETCH_HEAD)" = "$STAGED"
umask 077
ROOT="$(mktemp -d /tmp/local-embedding-deps.XXXXXXXX)"
mkdir "$ROOT/evidence" "$ROOT/private"
E="$ROOT/evidence"
git worktree add --detach "$ROOT/candidate" "$STAGED"
OLDPY="$PROD/.venv/bin/python"
RUN="$ROOT/candidate/scripts/qualify_reranker.py"
CMP="$ROOT/candidate/scripts/compare_dependency_runtime.py"
PID="$(systemctl --user show local_embedding.service -p MainPID --value)"
"$OLDPY" "$RUN" config "$PID" > "$E/effective-config.json"
uv pip list --python "$OLDPY" --format json > "$E/old-installed.json"
uv pip check --python "$OLDPY" > "$E/old-pip-check.txt" 2>&1
git -C "$PROD" show "$OLD:uv.lock" > "$E/old-uv.lock"
```

Audit all eight direct dependencies and transitive lock entries against live PyPI stable non-yanked releases, Python 3.12/platform wheel availability and resolver constraints. Record UTC lookup date, source URL, installed/locked/latest stable/resolved versions, compatibility or deferral reason, relevant upstream change notes (especially ORT, NumPy, FastAPI/Starlette/Pydantic, tokenizers, Hugging Face Hub, HTTPX/Uvicorn), and security advisory IDs/results before/after. Use official package index and upstream notes; do not substitute stale web snippets for resolver. Existing ORT range >=1.27,<1.30 blocks 1.32.0 (PyPI published Nov 13 2026). Central authorizes exactly the manifest replacement onnxruntime>=1.32,<1.33 if stable 1.32.x CPU wheels resolve on existing Python; do not widen past 1.32.x or alter other constraints. If live latest exceeds this minor, report as explicitly deferred pending compatibility review. No prerelease/yanked packages; no intentional downgrade except demonstrated resolver need with reason (block promotion for unexplained downgrade). No new indexes, insecure transport, force/override constraints or arbitrary packages.

In candidate worktree apply the exact one-line manifest change above only after verifying the preimage once (if incompatible leave prior manifest and report). Then:
```bash
cd "$ROOT/candidate"
uv lock --upgrade --prerelease disallow --python "$OLDPY"
uv lock --check
git diff --check
git diff --stat
git diff -- pyproject.toml uv.lock
uv export --locked --no-dev --no-emit-project --format requirements-txt -o "$E/new-requirements.txt"
```
Record exits and preserve new uv.lock. Export old lock similarly from an exact OLD detached worktree (not production, no writes to original lock). Run a current stable pip-audit in a separate tool environment (e.g. uvx pip-audit --requirement <export> --no-deps --disable-pip; confirm installed help), with OSV or PyPI advisory service; record tool version, advisory source, raw exit/output, coverage/skips. Audit target is the locked service graph, not the audit tool's graph. No dependency install into production for audit. Vulnerability finding is not a clean audit; do not suppress. Block promotion on new/unresolved applicable high/critical or known exploitable service vulnerability; report other findings and missing coverage. Registry/advisory service failure must be reported separately; do not claim clean scan. If no version delta and no manifest change, report no-op, no activation required.

Build candidate runtime at a durable new path under $HOME/.local/share/local_embedding/venvs using mktemp -d (not /tmp); record exact path and do not relocate it after install. Check it is outside the production checkout, owned by user, accessible under current unit restrictions, not a symlink. Use the same original Python executable/version; no Python download or update. The environment must not install an editable project referencing the scratch tree.
```bash
install -d -m 700 "$HOME/.local/share/local_embedding/venvs"
NEWENV="$(mktemp -d "$HOME/.local/share/local_embedding/venvs/deps.XXXXXXXX")"
cd "$ROOT/candidate"
UV_PROJECT_ENVIRONMENT="$NEWENV" uv sync --locked --no-dev --no-install-project --python "$OLDPY"
NEWPY="$NEWENV/bin/python"
uv pip check --python "$NEWPY"
uv pip list --python "$NEWPY" --format json > "$E/new-installed.json"
"$NEWPY" -m py_compile local_embedding.py test_local_embedding.py scripts/qualify_reranker.py scripts/compare_dependency_runtime.py
```
Compare all effective installed distributions to resolved lock for current platform; capture versions and actual import locations, no unintended extras. Validate old/new Python build equality. Test in separate test environment with exact candidate lock and stable pytest overlay, record pytest version and runtime package list from same test process; require all locked service versions unchanged by overlay.
```bash
HOST=127.0.0.1 RERANKER_PROXY_MAX_CONCURRENCY=1 RERANKER_BACKEND=onnx RERANKER_ONNX_PROVIDER=CPUExecutionProvider PYTHON_DOTENV_DISABLED=1 \
UV_PROJECT_ENVIRONMENT="$ROOT/test-venv" uv run --locked --python "$OLDPY" --with pytest python -c 'import importlib.metadata as m, json, pytest; print(json.dumps(sorted((d.metadata["Name"],d.version) for d in m.distributions()))); raise SystemExit(pytest.main(["-q"]))' > "$E/pytest.txt" 2>&1
```
All 13 existing tests must pass; no source/test modifications. Verify compilation/imports, test/runtime version fidelity, uv lock check and dependency graph. Do not work around substantive incompatibility by editing code. A blocked newest package may be retained at original qualified version only with explicit resolver/advisory/compatibility evidence and one bounded re-resolution (no repeated empirical tuning); if ORT cap cannot qualify restore original range and report. No new unresolved high-risk advisory. Record all failed attempts.

## 2. Actual-model comparison

Reuse unchanged scripts/qualify_reranker.py, run BOTH arms with --mode candidate --arena true because both use the accepted batched source. New comparator is separate so the old acceptance producer is unchanged. Use the same source path, pinned cached model/tokenizer, original effective config, same Python build, same host state; dependency graph is the only intentional contrast. Before downtime verify candidate tests, advisory disposition and rollback readiness. Stop only local_embedding.service during quiescent maintenance; require 0 MainPID and >=10 GiB available RAM, TEI untouched. Sequential fresh processes, 8 GiB cgroup memory, no swap, timeout 300s each; fail closed if cap not available. Restore old service on failure, do not rerun native failed arms to fish for passing result.

```bash
cd "$ROOT/candidate"
systemctl --user stop local_embedding.service
systemctl --user show local_embedding.service -p ActiveState -p MainPID
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 /usr/bin/timeout --kill-after=10s 300s "$OLDPY" "$RUN" benchmark --source "$ROOT/candidate" --config "$E/effective-config.json" --mode candidate --arena true > "$E/old-runtime.jsonl" 2> "$E/old-runtime.stderr"
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 /usr/bin/timeout --kill-after=10s 300s "$NEWPY" "$RUN" benchmark --source "$ROOT/candidate" --config "$E/effective-config.json" --mode candidate --arena true > "$E/new-runtime.jsonl" 2> "$E/new-runtime.stderr"
"$NEWPY" "$CMP" --baseline "$E/old-runtime.jsonl" --candidate "$E/new-runtime.jsonl" > "$E/comparison.json"
```
Both exits 0 and comparator PASS required. 12 cases, exact source/config/model/tokenizer/inputs/Python identity; record ORT difference intentionally, verify full installed distributions separately. Preserve raw mixed JSON/log output. Score delta <=.02; no reversal or tie of old separations >.04; median latency <=max(1.25x, old+5ms); per-case sampled peak, final idle and cgroup peak <=max(1.25x, old+64MiB); repeat retained growth <=256MiB; absolute prior limits (6GiB cgroup peak, 4GiB idle, 120s execution; zero limit/OOM events). No further memory reduction requirement. If any gate fails, restore accepted runtime and return evidence. No arena-off experiment.

## 3. Single dependency commit and conditional activation

Only after audit, deterministic and actual-model gates pass: commit only pyproject.toml and uv.lock in detached candidate worktree, parent exactly STAGED. If unchanged no new dependency commit needed. Verify full changed-path inventory, exact head/tree/blobs, and lock check. Publish once to existing working branch using ordinary non-force push with exact precondition: read remote head via git ls-remote --exit-code origin refs/heads/$BRANCH; must equal STAGED. Push HEAD:refs/heads/$BRANCH from candidate; no force, no retry until authoritative readback. Confirm remote exact new head. Concurrent ref drift or ambiguous write: restore old service and stop; no blind retries. No PR creation or merge. Commit remains staged even if activation later rolls back.

Production activation: check tracked clean and OLD, .env/unit unchanged and existing .venv is original directory (not symlink). Preserve preimages privately, original PID identity and old environment inventory. New environment must be complete at NEWENV and new source exact published commit. Stop only target unit if not already stopped. Switch production via git switch --detach "$NEWHEAD" (no reset/clean). Keep unit ExecStart unchanged by moving original .venv to a unique unused sibling path under production directory (e.g. "$PROD/.venv.rollback-deps-<unique>" with absent path check) and create symlink "$PROD/.venv" -> "$NEWENV". Never move candidate environment itself, because installed scripts have absolute shebangs. Original directory restored to original path on rollback. Verify symlink target, candidate python imports/installed versions and lock hash. Start unit once, 60s readiness; fresh PID, cwd, argv, interpreter and live installed package identity (resolved entrypoint/shebang and /proc maps or package paths as applicable), no old process. Run "$NEWPY" "$RUN" smoke "$NEWPID"; verify healthy TEI, CPU ONNX, arena on, 1024 finite embedding, both rerank endpoints, 413 cap, config unchanged, zero unexpected service errors, proportional memory, swap and cgroup state. Compare smoke scores by document index with accepted synthetic fixture or same fixed baseline smoke if available, using .02 tolerance; absent historical fixture report limitation. Retain old venv and rollback path. On any activation failure stop new unit; remove ONLY the exact symlink created by this phase after target verification (unlink, never recursive deletion); move saved old directory back to original path after confirming destination absent; switch --detach OLD; verify config/old versions/start health. If state changed unexpectedly do not overwrite; escalate. Restore old service on every failed path after stop. Do not replace .env or unit absent an authorized change. Preserve untracked files. No PR or main merge.

## 4. Evidence

Required private archive: exact old/staged/final/remote commit/tree/blobs; current/old/new Python and uv versions, package and import identity, before/after lock and direct/transitive version/advisory ledger with sources, resolver output and exits, complete diff, exported requirements, audits, test/compile/check receipts, old/new benchmark original JSONL/stderr/exits/comparison, effective config allowlist, production before/after process identity/health/smoke/memory/lock/venv and rollback receipt if triggered. Source identity -> Git and hashes; freshness/security -> index and advisory receipts; correctness -> locked tests; model quality/performance -> paired records; activation -> fresh process smoke. All required artifacts or explicit omissions with reasons. Keep private backups, .env, auth, real prompts, credentials, model/weights, venv, unrelated data outside archive. Screen outputs, preserve original receipts locally. Manifest with per-file SHA256 and byte sizes, provenance and criterion, verify full inventory and archive regular file paths. tar -C "$ROOT" -czf "$ROOT/local-embedding-dependencies.tar.gz" evidence; tar -tzf and sha256sum; provide archive + digest through private attachment (if unavailable provide exact local path for operator upload). Public branch contains only staged code/docs plus authorized manifest/lock commit. No raw host evidence push. Report actual active source/venv, old/new package versions, holds, advisories, all gates PASS/FAIL/BLOCKED/NOT_REQUIRED, actual harness, and canonical friction ledger per kickoff. Stop once qualified and promoted or safely rolled back. Central retains final acceptance and main integration.
