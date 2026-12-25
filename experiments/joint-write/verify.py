"""Audit the four-arm replay from redacted relative event and step records."""
from collections import defaultdict
import csv
from math import ceil
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bench"))
import mix_plan
from session_budget import Budget

# Read the same threshold function used by the live scheduler, without vLLM.
with patch.dict(sys.modules, {"vllm.v1.core.sched.async_scheduler": SimpleNamespace(AsyncScheduler=object)}):
    from late_scheduler import limit


def load(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def p95(samples):
    return sorted(samples)[ceil(.95 * len(samples)) - 1]


def measure(rows, window, arm):
    """Compute individual request metrics before taking a percentile."""
    max_offload = Budget().tokens(8) if arm in ("quota", "both") else 0
    batches = defaultdict(list)
    first, interval, gaps, groups = [], [], [], []
    for row in rows:
        assert int(row["quota"]) == max_offload
        times = list(map(float, row["event_ms"].split()))
        lengths = list(map(int, row["counts"].split()))
        assert 2 <= len(times) == len(lengths) <= 16 and sum(lengths) == 16 and min(lengths) >= 1
        assert times == sorted(times) and 0 <= times[0] <= times[-1] <= float(row["elapsed_ms"])
        first.append(times[0])
        interval.append((times[-1] - times[0]) / 15)
        gaps.append(max(b - a for a, b in zip(times, times[1:])))
        groups.append(int(row["output_group"]))
        start = float(row["start_ms"])
        batches[int(row["batch"])].append((start, start + float(row["elapsed_ms"])))
    finish = 0.
    assert min(t[0] for t in batches[0]) == 0
    for i in range(len(batches)):
        assert 1 <= len(batches[i]) <= 2
        assert min(t[0] for t in batches[i]) >= finish - 1e-5
        finish = max(t[1] for t in batches[i])
    assert sum(int(r["length"]) for r in rows) == sum(int(window[k]) for k in ("gpu", "host", "compute"))
    assert int(window["writes"]) % 512 == int(window["reads"]) % 512 == 0
    assert int(window["reads"]) >= int(window["host"])
    if max_offload:
        assert int(window["writes"]) <= max_offload * len(rows)
    return dict(tps=len(rows)*16*1000 / finish, ttft=p95(first), tpot=p95(interval),
                stalls=sum(g > 100 for g in gaps), outputs=groups)


def audit(folder):
    held = defaultdict(list)
    for row in load(HERE.parent / "evidence/decode/requests.csv"):
        if row["label"] in ("A-1-quota", "B-1-quota"):
            held[row["label"][0]].append((row["input_sha256"], row["batch"], row["input_tokens"]))
    assert [len(held[k]) for k in "AB"] == [36, 40]
    calls = defaultdict(list)
    for row in load(folder / "requests.csv"):
        calls[int(row["order"])].append(row)
    observed = {}
    enabled, emitted = {}, defaultdict(int)
    windows = load(folder / "windows.csv")
    for i, (w, (name, rep, policy)) in enumerate(zip(windows, mix_plan.runs("AB", 8), strict=True)):
        assert int(w["order"]) == i and w["label"] == f"{name}-{rep}-{policy}"
        arm = mix_plan.treatment(rep, policy)
        enabled[i] = rep > 4
        rows = calls.pop(i)
        assert [(r["input_sha256"], r["batch"], r["length"]) for r in rows] == held[name]
        observed[name, (rep - 1) % 4 + 1, arm] = measure(rows, w, arm)
        emitted[i] = len(rows) * 16
    assert not calls and len(observed) == 32
    count = selected = 0
    last = None
    for row in load(folder / "steps.csv"):
        count += 1
        i, seq, decoding, pos, cap, largest, total, sent = map(int, (
            row[k] for k in ("order", "seq", "decoding", "progress", "limit", "largest", "total", "emitted")))
        assert last is None or seq == last + 1
        last = seq
        assert 0 <= largest <= total <= 1024 and total > 0 and decoding >= 0
        assert cap == limit(enabled[i], decoding, {} if pos < 0 else {"prefill": pos})
        emitted[i] -= sent
        if cap == 384:
            selected += 1
            assert largest <= 384
    assert count and not any(emitted.values())
    print(f"32 windows, 1216 requests, {selected}/{count} steps selected the 384-token bound")
    return observed, count, selected


def report(observed):
    print("Window  round   arm   token/s   P95 TTFT (ms)   P95 TPOT (ms)   stalls >100ms")
    for (window, rnd, arm), row in observed.items():
        print(f"{window:>3} {rnd:>6} {arm:>9} {row['tps']:9.3f} {row['ttft']:14.3f} "
              f"{row['tpot']:14.3f} {row['stalls']:12}")
    stalls = {arm:sum(v["stalls"] for k, v in observed.items() if k[2] == arm)
              for arm in mix_plan.ARMS}
    print("Calls with at least one gap >100 ms (304 calls/arm):", stalls)
    effects = {}
    print("Paired medians (token/s, P95 TTFT, P95 TPOT), full output matches")
    for ref, test in (("default", "quota"), ("default", "protect"),
                      ("default", "both"), ("quota", "both")):
        for name in "AB":
            pairs = [(observed[name, j, ref], observed[name, j, test]) for j in range(1, 5)]
            delta = [round(median((b[k]/a[k] - 1) * 100 for a, b in pairs), 2)
                     for k in ("tps", "ttft", "tpot")]
            same = sum(x == y for a, b in pairs for x, y in zip(a["outputs"], b["outputs"], strict=True))
            print(name, ref, "->", test, *(f"{d:+.2f}%" for d in delta), same, "/",
                  sum(len(a["outputs"]) for a, _ in pairs))
            effects[name, ref, test] = delta, same
    return stalls, effects


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        raise SystemExit("usage: python verify.py [NEW_TABLE_DIR] (no -O)")
    archived = len(sys.argv) == 1
    observations, count, selected = audit(HERE / "evidence" if archived else Path(sys.argv[1]))
    stalls, effects = report(observations)
    if archived:
        assert (count, selected) == (26589, 767)
        assert stalls == {"default":18, "quota":27, "protect":8, "both":8}
        assert effects["A", "default", "both"] == ([9.87, -19.85, -9.96], 132)
        assert effects["B", "default", "both"] == ([12.34, -17.05, -15.51], 148)
        assert effects["A", "quota", "both"] == ([-.19, .75, -9.38], 141)
        assert effects["B", "quota", "both"] == ([-.04, -1.16, -7.33], 153)
        print("Archived comparisons verified.")
