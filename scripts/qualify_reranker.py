#!/usr/bin/env python3
"""Offline, bounded reranker qualification with JSONL phase receipts.

Run only in a fresh memory-limited cgroup. No private requests or model
downloads. Each invocation imports the selected exact worktree and exits.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import threading
import time

CONFIG_KEYS = {
    "RERANKER_ENABLED", "RERANKER_BACKEND", "RERANKER_ONNX_REPO_ID",
    "RERANKER_ONNX_REVISION", "RERANKER_ONNX_MODEL_FILE",
    "RERANKER_ONNX_TOKENIZER_FILE", "RERANKER_ONNX_MAX_LENGTH",
    "RERANKER_ONNX_PROVIDER", "RERANKER_CPU_THREADS",
    "RERANKER_ONNX_LOCAL_FILES_ONLY", "RERANKER_PROXY_MAX_CONCURRENCY",
    "RERANKER_PROXY_MAX_WAITERS", "RERANKER_PROXY_ACQUIRE_TIMEOUT_SECONDS",
    "RERANKER_REQUEST_TIMEOUT_SECONDS", "RERANKER_BATCH_DOCUMENTS",
    "RERANKER_MAX_DOC_CHARS", "RERANKER_MAX_QUERY_CHARS",
    "RERANKER_MAX_DOCUMENTS", "RERANKER_ONNX_CPU_MEM_ARENA",
}
GIB = 1024 ** 3
MIB = 1024 ** 2


def emit(**row):
    print(json.dumps(row, sort_keys=True, allow_nan=False), flush=True)


def capture_config(pid):
    env = dict(
        item.split("=", 1)
        for item in Path(f"/proc/{pid}/environ").read_bytes().decode(
            errors="surrogateescape"
        ).split("\0")
        if "=" in item
    )
    return {k: env[k] for k in sorted(CONFIG_KEYS) if k in env}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_mem():
    fields = {}
    for line in Path("/proc/self/smaps_rollup").read_text().splitlines():
        key, sep, value = line.partition(":")
        if sep and key in ("Rss", "Pss", "SwapPss"):
            fields[key] = int(value.split()[0]) * 1024
    if set(fields) != {"Rss", "Pss", "SwapPss"}:
        raise RuntimeError("incomplete proportional memory accounting")
    fields["footprint"] = fields["Pss"] + fields["SwapPss"]
    return fields


def scope():
    path = Path("/proc/self/cgroup").read_text().strip()
    if not path.startswith("0::/") or "\n" in path:
        raise RuntimeError("requires unified cgroup v2")
    root = Path("/sys/fs/cgroup") / path.removeprefix("0::/")
    mem = (root / "memory.max").read_text().strip()
    swap = (root / "memory.swap.max").read_text().strip()
    if mem == "max" or not 0 < int(mem) <= 8 * GIB or swap != "0":
        raise RuntimeError("requires <=8 GiB cgroup memory.max and zero swap")
    return root


def workload(count, long):
    query = "Which document explains how neurons communicate using synapses?"
    topics = (
        "Neurons communicate across synapses through chemical neurotransmitters. ",
        "The history of medieval architecture includes stone bridges and towers. ",
        "Synaptic transmission involves vesicles, receptors and electrical signals. ",
        "A recipe for baking bread includes flour, water, yeast and salt. ",
        "Glial cells support neurons and influence synaptic plasticity. ",
        "Ocean tides are influenced by the gravitational pull of the moon. ",
    )
    docs = []
    for idx in range(count):
        topic = topics[idx % len(topics)]
        text = f"Document {idx}: " + topic * (25 if long else 1 + idx % 3)
        docs.append(text[:1800])
    return query, docs


def benchmark(args):
    root = scope()
    cfg = json.loads(Path(args.config).read_text())
    if not isinstance(cfg, dict) or not set(cfg) <= CONFIG_KEYS:
        raise RuntimeError("invalid allowlisted runtime config")
    if not all(isinstance(v, str) for v in cfg.values()):
        raise RuntimeError("configuration values must be strings")
    if cfg.get("RERANKER_BACKEND") != "onnx" or cfg.get("RERANKER_ONNX_PROVIDER") != "CPUExecutionProvider":
        raise RuntimeError("wrong backend")
    if not cfg.get("RERANKER_ONNX_REVISION"):
        raise RuntimeError("model revision must be pinned")
    # Disable dotenv discovery and use captured effective non-secret values.
    for key in CONFIG_KEYS:
        os.environ.pop(key, None)
    os.environ.update(cfg)
    os.environ.update(HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1",
                      PYTHON_DOTENV_DISABLED="1",
                      RERANKER_ONNX_LOCAL_FILES_ONLY="true",
                      RERANKER_ONNX_CPU_MEM_ARENA=args.arena)
    source = Path(args.source).resolve()
    sys.path.insert(0, str(source))
    import local_embedding as s
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    if Path(s.__file__).resolve() != source / "local_embedding.py":
        raise RuntimeError("wrong source import")
    if args.mode == "candidate" and not hasattr(s.OnnxRerankerEngine, "compute_batched"):
        raise RuntimeError("candidate lacks batch loop")
    if args.mode == "baseline" and hasattr(s.OnnxRerankerEngine, "compute_batched"):
        raise RuntimeError("wrong baseline")
    if s.RERANKER_BATCH_DOCUMENTS != 8 or s.RERANKER_ONNX_MAX_LENGTH != 4096:
        raise RuntimeError("unexpected deployed batch/token budget")
    files = {}
    for name in (s.RERANKER_ONNX_MODEL_FILE, s.RERANKER_ONNX_TOKENIZER_FILE):
        path = hf_hub_download(repo_id=s.RERANKER_ONNX_REPO_ID, filename=name,
                               revision=s.RERANKER_ONNX_REVISION, local_files_only=True)
        files[name] = {"sha256": digest(path), "bytes": Path(path).stat().st_size}
    emit(event="identity", mode=args.mode, arena=args.arena,
         source_sha256=digest(s.__file__), runtime=sys.version,
         ort=ort.__version__, config=cfg, model_files=files,
         memory_max=int((root / "memory.max").read_text()),
         swap_max=int((root / "memory.swap.max").read_text()))
    stop_sample = threading.Event()
    sample_errors = []
    peak = [0]
    samples = [0]

    def sample():
        while not stop_sample.is_set():
            try:
                peak[0] = max(peak[0], read_mem()["footprint"])
                samples[0] += 1
            except Exception as exc:
                sample_errors.append(type(exc).__name__)
                return
            stop_sample.wait(0.1)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    engine = s.OnnxRerankerEngine(
        repo_id=s.RERANKER_ONNX_REPO_ID, model_file=s.RERANKER_ONNX_MODEL_FILE,
        tokenizer_file=s.RERANKER_ONNX_TOKENIZER_FILE,
        max_length=s.RERANKER_ONNX_MAX_LENGTH, threads=s.RERANKER_CPU_THREADS,
        provider=s.RERANKER_ONNX_PROVIDER, revision=s.RERANKER_ONNX_REVISION,
        local_files_only=True,
    )
    try:
        started = time.monotonic()
        engine.load()
        emit(event="startup", seconds=time.monotonic()-started,
             memory=read_mem(), providers=engine.session.get_providers(),
             cpu_mem_arena=engine.session.get_session_options().enable_cpu_mem_arena)
        for count, long, reps in [(1, False, 3), (8, False, 3), (17, True, 3), (32, True, 3)]:
            query, docs = workload(count, long)
            payload = json.dumps([query, docs], ensure_ascii=True).encode()
            for rep in range(reps):
                peak[0] = read_mem()["footprint"]
                before = samples[0]
                emit(event="begin", count=count, rep=rep, input_sha256=hashlib.sha256(payload).hexdigest())
                started = time.monotonic()
                if args.mode == "baseline":
                    scores = engine.compute(query, docs)
                else:
                    scores = engine.compute_batched(query, docs, threading.Event())
                seconds = time.monotonic()-started
                after = read_mem()
                if len(scores) != count or not all(math.isfinite(x) and 0 <= x <= 1 for x in scores):
                    raise RuntimeError("invalid scores")
                time.sleep(1)
                retained = read_mem()
                emit(event="case", count=count, rep=rep, scores=scores,
                     seconds=seconds, after=after, retained=retained,
                     sampled_peak=max(peak[0], after["footprint"], retained["footprint"]),
                     samples=samples[0]-before)
        time.sleep(10)
        if sample_errors:
            raise RuntimeError("memory sampler failed: " + str(sample_errors))
        emit(event="complete", idle=read_mem(),
             max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
             cgroup_peak=int((root / "memory.peak").read_text()),
             memory_events=(root / "memory.events").read_text())
    finally:
        stop_sample.set()
        monitor.join()


def compare(args):
    import statistics
    def load(path):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()
                if line.startswith("{")]
        identity = next(r for r in rows if r["event"] == "identity")
        startup = next(r for r in rows if r["event"] == "startup")
        cases = {(r["count"], r["rep"]): r for r in rows if r["event"] == "case"}
        complete = next(r for r in rows if r["event"] == "complete")
        begins = {(r["count"], r["rep"]): r["input_sha256"] for r in rows if r["event"] == "begin"}
        return identity, startup, cases, complete, begins
    b, bs, bc, be, bi = load(args.baseline)
    c, cs, cc, ce, ci = load(args.candidate)
    expected = {(n, r) for n in (1, 8, 17, 32) for r in range(3)}
    failures = []
    def need(condition, reason):
        if not condition:
            failures.append(reason)
    need(b["mode"] == "baseline" and c["mode"] == "candidate", "mode")
    need(b["config"] == c["config"] and b["model_files"] == c["model_files"]
         and b["ort"] == c["ort"] and b["runtime"] == c["runtime"], "identity mismatch")
    need(bs["providers"] == cs["providers"] == ["CPUExecutionProvider"], "provider")
    need(bs["cpu_mem_arena"] is True and cs["cpu_mem_arena"] == (c["arena"] == "true"), "arena readback")
    need(set(bc) == set(cc) == set(bi) == set(ci) == expected and bi == ci, "case coverage/input identity")
    metrics = {}
    for n in (1, 8, 17, 32):
        base = [bc[n, r] for r in range(3)]
        cand = [cc[n, r] for r in range(3)]
        for old, new in zip(base, cand):
            x, y = old["scores"], new["scores"]
            need(len(x) == len(y) == n, f"score count {n}")
            need(max(abs(i-j) for i,j in zip(x,y)) <= 0.02, f"score delta {n}")
            need(all((x[i]-x[j])*(y[i]-y[j]) >= 0 for i in range(n)
                     for j in range(i) if abs(x[i]-x[j]) > 0.04), f"separated rank {n}")
            need(new["seconds"] < 120, f"execution budget {n}")
            need(new["samples"] > 0, f"memory sampling {n}")
        old_time = statistics.median(r["seconds"] for r in base)
        new_time = statistics.median(r["seconds"] for r in cand)
        need(new_time <= old_time * (1.5 if n <= 8 else 2.0), f"latency {n}")
        growth = cand[-1]["retained"]["footprint"] - cand[0]["retained"]["footprint"]
        need(growth <= 256 * MIB, f"repeat growth {n}")
        metrics[str(n)] = {"baseline_median_seconds": old_time, "candidate_median_seconds": new_time,
                           "baseline_peak": max(r["sampled_peak"] for r in base),
                           "candidate_peak": max(r["sampled_peak"] for r in cand),
                           "candidate_repeat_growth": growth}
    need(ce["cgroup_peak"] <= 6 * GIB, "candidate cgroup peak >6 GiB")
    need(ce["idle"]["footprint"] <= 4 * GIB, "candidate idle >4 GiB")
    need(all(int(line.split()[1]) == 0 for line in ce["memory_events"].splitlines()
             if line.split()[0] in ("oom", "oom_kill", "max")), "candidate hit cgroup limit")
    improved = (metrics["32"]["candidate_peak"] <= 0.8 * metrics["32"]["baseline_peak"]
                or ce["idle"]["footprint"] <= 0.8 * be["idle"]["footprint"])
    emit(event="comparison", passed=not failures, failures=failures, metrics=metrics,
         measured_memory_reduction_20pct=improved,
         baseline_idle=be["idle"], candidate_idle=ce["idle"],
         baseline_cgroup_peak=be["cgroup_peak"], candidate_cgroup_peak=ce["cgroup_peak"])
    return int(bool(failures))


def smoke(pid):
    import httpx
    env = dict(item.split("=", 1) for item in Path(f"/proc/{pid}/environ").read_bytes().decode(
        errors="surrogateescape").split("\0") if "=" in item)
    key = env.get("LOCAL_PROXY_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else {}
    with httpx.Client(base_url="http://127.0.0.1:8004", headers=headers,
                      timeout=150, trust_env=False) as client:
        h = client.get("/health")
        h.raise_for_status()
        v = h.json()
        assert v["status"] == "ok" and v["embedding_model_loaded"] and v["reranker_model_loaded"]
        assert v["reranker_backend"] == "onnxruntime-cpu"
        assert v["reranker_admission"]["batch_documents"] == 8
        assert v["reranker_admission"]["max_concurrency"] == 1
        assert v["reranker_server"]["reranker_active_providers"] == ["CPUExecutionProvider"]
        emit(event="health", status=h.status_code, backend=v["reranker_backend"],
             admission=v["reranker_admission"], arena=v["reranker_server"]["cpu_mem_arena"],
             embedding_model=v["embedding_model_id"], reranker_model=v["reranker_model_id"])
        e = client.post("/v1/embeddings", json={"model": "embed", "input": "synthetic neuron test"})
        e.raise_for_status()
        vector = e.json()["data"][0]["embedding"]
        assert len(vector) == 1024 and all(math.isfinite(x) for x in vector)
        emit(event="embedding", status=e.status_code, dimensions=len(vector),
             response_sha256=hashlib.sha256(e.content).hexdigest())
        query, docs = workload(17, False)
        for endpoint in ("/v1/rerank", "/v2/rerank"):
            r = client.post(endpoint, json={"model": "rerank", "query": query, "documents": docs})
            r.raise_for_status()
            rows = r.json()["results"]
            assert sorted(x["index"] for x in rows) == list(range(17))
            scores = [x["relevance_score"] for x in rows]
            assert all(math.isfinite(x) and 0 <= x <= 1 for x in scores)
            assert scores == sorted(scores, reverse=True)
            emit(event="rerank", endpoint=endpoint, status=r.status_code, results=rows)
        limit = v["reranker_admission"]["max_documents"]
        assert limit == 512
        r = client.post("/v1/rerank", json={"model": "rerank", "query": "test", "documents": ["x"]*(limit+1)})
        assert r.status_code == 413 and "at most 512 documents" in r.json()["detail"]
        emit(event="oversize", status=r.status_code, detail=r.json()["detail"])


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("config")
    p.add_argument("pid", type=int)
    p = sub.add_parser("benchmark")
    p.add_argument("--source", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--mode", choices=["baseline", "candidate"], required=True)
    p.add_argument("--arena", choices=["true", "false"], default="true")
    p = sub.add_parser("compare")
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    p = sub.add_parser("smoke")
    p.add_argument("pid", type=int)
    args = parser.parse_args()
    if args.command == "config":
        emit(**capture_config(args.pid))
    elif args.command == "benchmark":
        benchmark(args)
    elif args.command == "compare":
        return compare(args)
    else:
        smoke(args.pid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
