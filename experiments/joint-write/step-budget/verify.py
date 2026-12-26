"""Reconstruct paired comparisons from the exported numeric records with stdlib."""
import argparse
import csv
import gzip
import sys
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

from extract import HERE, sensitivity, policy


def read(path):
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def grouped(path):
    groups = defaultdict(list)
    for row in read(path):
        groups[int(row["order"])].append(row)
    return groups


def check_steps(rows, arm, n):
    emitted = mixed = heavy = preemptions = 0
    for r in rows:
        rule = policy.allocation(arm, int(r["decode"]), int(r["candidates"]),
                                 int(r["progress"]))
        assert rule == tuple(int(r[k]) for k in ("preset", "cap", "limit"))
        parts = r["parts"].split()
        assert parts and all(x[-1] in "dp" and int(x[:-1]) > 0 for x in parts)
        decode = [int(x[:-1]) for x in parts if x.endswith("d")]
        pre = [int(x[:-1]) for x in parts if x.endswith("p")]
        assert len(decode) <= int(r["decode"]) and all(v == 1 for v in decode)
        assert sum(pre) <= rule.input_ceiling
        assert sum(pre) + sum(decode) <= rule.step_limit <= 1024
        if decode and pre:
            mixed += 1
            heavy += int(sum(pre) > 512)
            if arm == "aggregate":
                assert sum(pre) <= (384 if int(r["progress"]) >= 16384 else 512)
        preemptions += int(r["preemptions"])
        emitted += int(r["emitted"])
    assert emitted == n * 16 and mixed > 0
    return mixed, heavy, preemptions


def p95(xs):
    return sorted(xs)[ceil(.95 * len(xs)) - 1]


def metrics(rows, w, width, arm):
    quota = 6656 if arm in ("previous", "aggregate") else 0
    if w is not None:
        assert sum(int(r["length"]) for r in rows) == sum(int(w[k]) for k in ("compute", "host", "gpu"))
        assert int(w["reads"]) >= int(w["host"])
        assert int(w["reads"]) % 512 == int(w["writes"]) % 512 == 0
        if quota:
            assert int(w["writes"]) <= quota * len(rows)
    delays, intervals, elapsed, outputs = [], [], [], []
    stalls = gaps = 0
    batches = defaultdict(list)
    for r in rows:
        assert int(r["quota"]) == quota
        events = list(map(float, r["event_ms"].split()))
        counts = list(map(int, r["counts"].split()))
        assert len(events) == len(counts) >= 2 and sum(counts) == 16 and min(counts) > 0
        ms = float(r["elapsed_ms"])
        assert events == sorted(events) and 0 <= events[0] <= events[-1] <= ms
        t = float(r["start_ms"])
        batches[int(r["batch"])].append((t, t + ms))
        elapsed.append(ms)
        delays.append(events[0])
        intervals.append((events[-1] - events[0]) / 15)
        count = sum(b - a > 100 for a, b in zip(events, events[1:]))
        stalls += int(count > 0)
        gaps += count
        outputs.append(int(r["output_group"]))
    finish = 0
    assert min(x[0] for x in batches[0]) == 0
    assert max(map(len, batches.values())) == width
    for idx in range(len(batches)):
        assert batches[idx] and min(x[0] for x in batches[idx]) >= finish - 1e-5
        finish = max(x[1] for x in batches[idx])
    return dict(rate=len(rows)*16000/finish, ttft=p95(delays), tpot=p95(intervals),
                e2e=p95(elapsed), stalls=stalls, gaps=gaps, outputs=outputs)


def audit(root, width, extra=False):
    reference = grouped(HERE.parent / "evidence/requests.csv")
    reqs = grouped(root / "requests.csv.gz")
    steps = grouped(root / "allocations.csv.gz")
    order = (sensitivity if extra else policy.runs)("AB", 8)
    seq = None
    by = {}
    fixed = {}
    for i, (w, (group, rep, kind)) in enumerate(zip(read(root / "windows.csv"), order, strict=True)):
        label = f"{group}-{rep}-{kind}"
        assert int(w["order"]) == i and w["label"] == label
        arm = policy.tag(label)
        trial = (rep - 1) % 4 + 1
        work, data = steps.pop(i), reqs.pop(i)
        assert len(data) == {"A":36, "B":40}[group]
        signature = [(x["input_sha256"], x["length"]) for x in data]
        held = [(x["input_sha256"], x["length"]) for x in reference[0 if group == "A" else 4]]
        assert signature == held
        layout = [x["batch"] for x in data]
        assert layout == fixed.setdefault(group, layout)
        for row in work:
            if seq is not None:
                assert int(row["seq"]) == seq + 1
            seq = int(row["seq"])
        result = metrics(data, w, width, arm)
        result["mix"], result["heavy"], result["preempt"] = check_steps(work, arm, len(data))
        by[group, trial, arm] = result
    assert not reqs and not steps
    rounds = range(1, 3 if extra else 5)
    print(f"width {width}, {len(rounds)} rounds, paired median percent (new / reference - 1)")
    for base in ["previous", "native"] + ([] if extra else ["default"]):
        wins = same = n = 0
        for group in "AB":
            pairs = [(by[group, i, base], by[group, i, "aggregate"]) for i in rounds]
            deltas = [median(100*(b[k]/a[k]-1) for a, b in pairs)
                      for k in ("rate", "ttft", "tpot", "e2e")]
            wins += sum(b["tpot"] < a["tpot"] for a, b in pairs)
            same += sum(x == y for a, b in pairs for x, y in zip(a["outputs"], b["outputs"], strict=True))
            n += sum(len(a["outputs"]) for a, _ in pairs)
            print(group, base, "rate TTFT TPOT E2E:", *(f"{x:+.2f}%" for x in deltas))
        print("lower TPOT", wins, "/", len(rounds)*2, "identical outputs", same, "/", n)
    for arm in policy.ARMS:
        group_rows = [x for (_, _, k), x in by.items() if k == arm]
        if group_rows:
            print(arm, "stalled calls / gaps / mixed steps / mixed >512 / preemptions:",
                  *(sum(v[k] for v in group_rows) for k in ("stalls", "gaps", "mix", "heavy", "preempt")))
    return by


def stock():
    runs = grouped(HERE / "evidence/stock.csv.gz")
    observations = defaultdict(list)
    held = {width: grouped(HERE / "evidence" / f"c{width}a/requests.csv.gz") for width in (2, 4)}
    for i, order in enumerate(("ABYX", "BXAY", "XYBA", "YAXB")):
        for j, name in enumerate(order):
            width = 2 if name in "AB" else 4
            rows = runs.pop(i*4 + j)
            group = "A" if name in "AX" else "B"
            assert all(row["label"] == f"{name}-{i+1}-default" for row in rows)
            ref = held[width][0 if group == "A" else 4]
            for raw, expected in zip(rows, ref, strict=True):
                assert all(raw[k] == expected[k] for k in ("batch", "input_sha256", "length"))
            observations[width, group].append(metrics(rows, None, width, "stock"))
    assert not runs
    for k, group in sorted(observations.items()):
        print("stock", *k, "rate TTFT TPOT", *(round(median(x[f] for x in group), 2)
              for f in ("rate", "ttft", "tpot")))


def profiles():
    rows = list(read(HERE / "evidence/profile.csv"))
    for group in "AB":
        for k in ("previous", "aggregate"):
            data = [r for r in rows if r["window"][0] == group and policy.tag(r["window"]) == k]
            mixed = [r for r in data if int(r["prefill"]) and int(r["decode"])]
            assert [int(r["step"]) for r in data] == list(range(len(data)))
            print("profile", group, k, "steps, mixed, median prefill and GPU span (ms):",
                  len(data), len(mixed), median(int(r["prefill"]) for r in mixed),
                  round(median(float(r["gpu_span_ms"]) for r in mixed), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path)
    parser.add_argument("--width", type=int, choices=(2, 4))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to keep the checks enabled")
    if args.run:
        if not args.width:
            parser.error("--run requires --width")
        audit(args.run, args.width)
    else:
        for width in (2, 4):
            for letter in "ab":
                audit(HERE / "evidence" / f"c{width}{letter}", width, letter == "b")
        profiles()
        stock()
        samples = list(read(HERE / "evidence/monitor.csv"))
        assert len(samples) == 6
        for r in samples:
            assert float(r["idle_s"]) >= 120 and int(r["samples"]) > 0
            assert not any(int(r[k]) for k in ("external_samples", "baseline_any_pid", "baseline_max_util"))
