#!/usr/bin/env python3
"""Compare two runs of the accepted batched engine across dependency sets."""
import argparse
import json
import math
from pathlib import Path
import statistics

MIB = 1024 ** 2
GIB = 1024 ** 3
EXPECTED = {(n, r) for n in (1, 8, 17, 32) for r in range(3)}


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.startswith("{")]
    def one(event):
        items = [r for r in rows if r["event"] == event]
        if len(items) != 1:
            raise ValueError(f"{path}: expected exactly one {event}")
        return items[0]
    def cases(event):
        items = [r for r in rows if r["event"] == event]
        index = {(r["count"], r["rep"]): r for r in items}
        if len(items) != len(EXPECTED) or set(index) != EXPECTED:
            raise ValueError(f"{path}: incomplete or duplicate {event} cases")
        return index
    return one("identity"), one("startup"), cases("begin"), cases("case"), one("complete")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--candidate", required=True)
    args = p.parse_args()
    b, bs, bi, bc, be = load(args.baseline)
    c, cs, ci, cc, ce = load(args.candidate)
    failures = []
    def need(ok, reason):
        if not ok:
            failures.append(reason)
    for key in ("source_sha256", "runtime", "config", "model_files", "memory_max", "swap_max"):
        need(b[key] == c[key], f"identity: {key}")
    need(b["mode"] == c["mode"] == "candidate", "both arms must use accepted batched source")
    need(b["arena"] == c["arena"] == "true", "arena")
    need(b["memory_max"] == 8*GIB and b["swap_max"] == 0, "scope")
    need(bs["providers"] == cs["providers"] == ["CPUExecutionProvider"], "provider")
    need(bs["cpu_mem_arena"] is True and cs["cpu_mem_arena"] is True, "arena readback")
    need(all(bi[k]["input_sha256"] == ci[k]["input_sha256"] for k in EXPECTED), "input identity")
    metrics = {}
    for n in (1, 8, 17, 32):
        old = [bc[n, r] for r in range(3)]
        new = [cc[n, r] for r in range(3)]
        max_delta = 0.0
        for a, z in zip(old, new):
            x, y = a["scores"], z["scores"]
            valid = len(x) == len(y) == n and all(math.isfinite(v) and 0 <= v <= 1 for v in x+y)
            need(valid, f"score validity {n}")
            if valid:
                delta = max(abs(i-j) for i,j in zip(x,y))
                max_delta = max(max_delta, delta)
                need(delta <= .02, f"score delta {n}")
                need(all((x[i]-x[j])*(y[i]-y[j]) > 0 for i in range(n)
                         for j in range(i) if abs(x[i]-x[j]) > .04), f"separated rank {n}")
            for r in (a,z):
                need(math.isfinite(r["seconds"]) and 0 < r["seconds"] < 120, f"execution budget {n}")
                need(r["samples"] > 0, f"memory samples {n}")
        bt = statistics.median(r["seconds"] for r in old)
        ct = statistics.median(r["seconds"] for r in new)
        bp = max(r["sampled_peak"] for r in old)
        cp = max(r["sampled_peak"] for r in new)
        growth = new[-1]["retained"]["footprint"] - new[0]["retained"]["footprint"]
        need(ct <= max(bt*1.25, bt+.005), f"median latency {n}")
        need(cp <= max(bp*1.25, bp+64*MIB), f"sampled peak regression {n}")
        need(growth <= 256*MIB, f"repeat growth {n}")
        metrics[str(n)] = dict(baseline_seconds=bt, candidate_seconds=ct,
                               baseline_peak=bp, candidate_peak=cp,
                               candidate_repeat_growth=growth, maximum_score_delta=max_delta)
    for label, row in (("baseline",be), ("candidate",ce)):
        events = dict(line.split() for line in row["memory_events"].splitlines())
        need(all(events.get(k) == "0" for k in ("max","oom","oom_kill")), f"{label} scope events")
        need(row["cgroup_peak"] <= 6*GIB and row["idle"]["footprint"] <= 4*GIB, f"{label} absolute memory")
    need(ce["idle"]["footprint"] <= max(be["idle"]["footprint"]*1.25, be["idle"]["footprint"]+64*MIB), "idle memory regression")
    need(ce["cgroup_peak"] <= max(be["cgroup_peak"]*1.25, be["cgroup_peak"]+64*MIB), "cgroup peak regression")
    print(json.dumps(dict(passed=not failures, failures=failures, metrics=metrics,
                          baseline_ort=b["ort"], candidate_ort=c["ort"],
                          baseline_idle=be["idle"], candidate_idle=ce["idle"],
                          baseline_cgroup_peak=be["cgroup_peak"], candidate_cgroup_peak=ce["cgroup_peak"]),
                     sort_keys=True, allow_nan=False))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
