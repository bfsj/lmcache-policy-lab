"""Recompute the paired comparisons from relative SSE and scheduling records.

Run from any directory with Python 3.11+. No GPU, weights or network required.
"""
import csv
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "bench"))
from session_budget import Budget
from session_bench import runs as write_runs
from direct_bench import runs as decode_runs


def scheduler_rule():
    """Only use the pure limit() function; no vLLM simulation or scheduler calls."""
    path = "vllm.v1.core.sched.async_scheduler"
    with patch.dict(sys.modules, {path: SimpleNamespace(AsyncScheduler=object)}):
        from late_scheduler import limit
        return limit


def rows(experiment, name):
    with (HERE / "evidence" / experiment / f"{name}.csv").open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def p95(values):
    data = sorted(values)
    return data[math.ceil(.95 * len(data)) - 1]


def different(a, b):
    """Class letters are comparable only at the same position of the same input."""
    return next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), 0)


def timing(call):
    counts = list(map(int, call["event_counts"].split()))
    times = list(map(float, call["event_ms"].split()))
    assert 2 <= len(counts) == len(times) <= 16 and min(counts) >= 1 and sum(counts) == 16
    assert re.fullmatch("[A-H]{16}", call["output_classes"])
    assert 0 <= times[0] and times == sorted(times) and times[-1] <= float(call["e2e_ms"])
    return times[0], (times[-1] - times[0]) / 15, max(b - a for a, b in zip(times, times[1:]))


def measure(calls, saved):
    assert len(calls) == int(saved["requests"]) == (36 if saved["label"][0] == "A" else 40)
    assert sum(int(c["input_tokens"]) for c in calls) == sum(
        int(saved[k]) for k in ("local_compute", "local_cache_hit", "external_kv_transfer")
    )
    by_batch = defaultdict(list)
    for c in calls:
        by_batch[int(c["batch"])].append(c)
    end = 0.
    for i in range(len(by_batch)):
        batch = by_batch[i]
        assert 1 <= len(batch) <= 2
        assert min(float(c["start_ms"]) for c in batch) >= end - 1e-5
        end = max(float(c["start_ms"]) + float(c["e2e_ms"]) for c in batch)
    first, avg, gaps = zip(*(timing(c) for c in calls))
    metrics = dict(duration_s=end / 1000, tps=16 * len(calls) / (end / 1000),
                   ttft_ms_p95=p95(first), tpot_ms_p95=p95(avg),
                   max_gap_ms_p95=p95(gaps), stalls=sum(g > 100 for g in gaps))
    for k, v in metrics.items():
        assert math.isclose(v, float(saved[k]), rel_tol=1e-8, abs_tol=1e-7), (saved["label"], k, v)
    assert int(saved["output_tokens"]) == len(calls) * 16
    return metrics


def audit(experiment):
    calls = defaultdict(list)
    for r in rows(experiment, "requests"):
        assert re.fullmatch("[0-9a-f]{64}", r["input_sha256"])
        assert r["max_offload"] == ("" if r["label"].endswith("default") else str(Budget().tokens(8)))
        calls[r["label"]].append(r)
    rounds = list(rows(experiment, "rounds"))
    schedule = write_runs if experiment == "write" else decode_runs
    expected = [f"{k}-{rep}-{arm}" for k, rep, arm in schedule("AB", 4)]
    assert list(calls) == [r["label"] for r in rounds] == expected
    results, identities, predictions = {}, {}, {}
    for i, saved in enumerate(rounds):
        assert int(saved["order"]) == i
        label = saved["label"]
        k, raw, mode = label.split("-")
        number = int(raw) - 1
        if experiment == "decode":
            mode = "late" if number >= 4 else "preset"
        key = (k, number % 4 + 1, mode)
        group = calls[label]
        ids = [(c["batch"], c["sid"], c["turn"], c["input_tokens"], c["input_sha256"]) for c in group]
        assert identities.setdefault(k, ids) == ids and len(set(ids)) == len(ids)
        results[key] = measure(group, saved)
        predictions[key] = [c["output_classes"] for c in group]

    arms = ("default", "quota") if experiment == "write" else ("preset", "late")
    print(f"\n{experiment}: {arms[0]} -> {arms[1]}")
    print("window round   TTFT-p95 ms    TPOT-p95 ms    longest-gap-p95 ms   token/s    stalls   equal")
    forks = Counter()
    for k in "AB":
        changes = defaultdict(list)
        for j in range(1, 5):
            a, b = (results[k, j, m] for m in arms)
            seqs = zip(*(predictions[k, j, m] for m in arms))
            mismatches = Counter(different(x, y) for x, y in seqs)
            forks.update(mismatches)
            values = []
            for key in ["ttft_ms_p95", "tpot_ms_p95", "max_gap_ms_p95", "tps"]:
                values.append(f"{a[key]:.2f}/{b[key]:.2f}")
                changes[key].append(100 * (b[key] / a[key] - 1))
            print(k, j, *values, f"{a['stalls']}/{b['stalls']}", f"{mismatches[0]}/{mismatches.total()}", sep="   ")
        print(k, "paired median", ", ".join(f"{m} {median(series):+.2f}%" for m, series in changes.items()))
    print("stalls >100 ms (out of 304 per arm):",
          *(sum(m["stalls"] for key, m in results.items() if key[2] == a) for a in arms))
    print("same full output:", forks[0], "/", forks.total(),
          "first mismatch position and count:", {n: forks[n] for n in sorted(forks) if n})
    for arm in arms:
        same = [x == y for k in "AB" for p, q in combinations(range(1, 5), 2)
                for x, y in zip(predictions[k, p, arm], predictions[k, q, arm])]
        print(f"within {arm}: {sum(same)}/{len(same)} identical")
    return ({r[1] for group in identities.values() for r in group},
            {r[4] for group in identities.values() for r in group})


def check_steps():
    limit = scheduler_rule()
    assert limit(True, 1, {"r": 16383}) == limit(False, 1, {"r": 16384}) == 512
    assert limit(True, 0, {"r": 16384}) == limit(True, 1, {}) == 512
    assert limit(True, 1, {"r": 16384}) == 384
    activated, largest, total = 0, 0, 0
    labels = []
    for row in rows("decode", "steps"):
        tag = row["label"]
        if not labels or tag != labels[-1]:
            labels.append(tag)
        total += 1
        context = int(row["max_context"])
        before = {} if context < 0 else {"running": context}
        cap = limit(int(tag.split("-")[1]) > 4, int(row["decoding"]), before)
        assert cap == int(row["threshold"])
        assert 0 <= int(row["largest_prefill"]) <= int(row["total"]) <= 1024
        if cap == 384:
            activated += 1
            largest = max(largest, int(row["largest_prefill"]))
    assert labels == [r["label"] for r in rows("decode", "rounds")]
    assert total == 12590 and activated == 414 and largest == 384
    print(f"{activated}/{total} scheduled steps selected 384, largest prefill on those steps: {largest}")


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable verification")
    assert Budget().params(8) == {"lmcache.max_offload_tokens": 6656}
    assert Budget().params(None) == {} and Budget().params(0) == {}
    train, hashes = audit("write")
    held, holdout_hashes = audit("decode")
    assert len(train) == len(held) == 32 and train.isdisjoint(held)
    assert len(hashes) == len(holdout_hashes) == 76 and hashes.isdisjoint(holdout_hashes)
    check_steps()
    print("All checks passed.")


if __name__ == "__main__":
    main()
