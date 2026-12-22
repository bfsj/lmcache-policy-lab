"""Audit archived Mooncake service windows. Python 3.11+, standard library only."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "bench"))
import joint_gpu
import retention_gpu

# The write-only benchmark has no second phase. The isolated read benchmark
# pre-populates the host cache and only records the post-reset phase.
CONFIG = {
    "admission": (("conversation", "toolagent"), ("cold",), "default", "write"),
    "promotion": (("half", "late"), ("before", "after"), "window", "promote"),
    "read": (("half", "late"), ("after",), "base", "all"),
    "combined": (("half", "late"), ("before", "after"), "default", "merge"),
}
COUNTS = {("conversation", "cold"): 27, ("toolagent", "cold"): 60,
          ("half", "before"): 49, ("half", "after"): 12,
          ("late", "before"): 32, ("late", "after"): 23}


def load(name):
    with (HERE / 'evidence' / name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def p95(values):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * .95) - 1]


def schedule():
    for study, (_, stages, _, _) in CONFIG.items():
        order = (joint_gpu.schedule() if study == 'admission' else
                 retention_gpu.schedule(flight=study == 'read', combo=study == 'combined'))
        for trace, rep, arm in order:
            for stage in stages:
                yield study, trace, rep, arm, stage


def audit():
    calls = defaultdict(list)
    for r in load("requests.csv"):
        calls[r["case"]].append(r)
    identities = {}
    cells = {}
    for key, w in zip(schedule(), load("windows.csv"), strict=True):
        study, trace, rep, arm, stage = key
        assert key == (w["study"], w["trace"], int(w["rep"]), w["arm"], w["stage"])
        tag = "-".join(map(str, key))
        assert tag == w["case"] and key not in cells
        rows = calls.pop(tag)
        assert len(rows) == int(w["n"]) == COUNTS[trace, stage]
        ids = {r["request_id"] for r in rows}
        assert len(ids) == len(rows)
        identity = sorted((r["request_id"], r["offset_ms"], r["prompt"], r["output"]) for r in rows)
        assert identities.setdefault((trace, stage), identity) == identity
        for r in rows:
            assert 2 <= int(r["output"]) <= 16
            assert 0 <= float(r["ttft_ms"]) <= float(r["last_ms"]) <= (
                float(r["end_ms"]) - float(r["start_ms"]))
            assert 0 <= int(r["apc"]) + int(r["host"]) <= int(r["prompt"])
            if r["skip"] == "1":
                assert int(r["host"]) == 0
            if int(r["promoted"]):
                assert r["skip"] == "1" and arm in ("promote", "merge", "merge2k")
            if r["cap"]:
                assert int(r["cap"]) % 512 == 0 and int(r["cap"]) <= int(r["prompt"])
        assert min(float(r["start_ms"]) for r in rows) == 0
        assert sum(int(r["apc"]) for r in rows) == int(w["local_cache_hit"])
        assert sum(int(r["host"]) for r in rows) == int(w["external_kv_transfer"])
        assert sum(int(r["prompt"]) for r in rows) == sum(
            int(w[k]) for k in ("local_compute", "local_cache_hit", "external_kv_transfer"))
        stores, reads = (json.loads(w[k]) for k in ("stored", "retrieved"))
        assert all(n > 0 and n % 512 == 0 for n in stores + reads)
        # Actual MP transfers and effective tokens credited by the scheduler
        # need not coincide when the end of a transferred block is recomputed.
        assert sum(reads) >= int(w["external_kv_transfer"])
        cells[key] = dict(
            seconds=max(float(r["end_ms"]) for r in rows) / 1000,
            output=sum(int(r["output"]) for r in rows),
            ttft=p95(float(r["ttft_ms"]) for r in rows),
            tpot=p95((float(r["last_ms"]) - float(r["ttft_ms"])) /
                     (int(r["output"]) - 1) for r in rows),
            results={r["request_id"]: r["output_group"] for r in rows},
            stored=sum(stores) // 512, read=sum(reads) // 512, read_ops=len(reads),
            compute=int(w["local_compute"]), overread=sum(reads)-int(w["external_kv_transfer"]),
            held=sum(int(r['held']) for r in rows))
    assert not calls and len(cells) == 192
    assert sum(len(c['results']) for c in cells.values()) == 5664
    return cells


def throughput(cells):
    return sum(c["output"] for c in cells) / sum(c["seconds"] for c in cells)


def compare(cells, study, ref, alt):
    traces, stages, _, _ = CONFIG[study]
    print(f"\n{study}: {ref} -> {alt}")
    same = total = 0
    result = []
    for trace in traces:
        diffs = []
        for rep in range(1, 5):
            a, b = ([cells[study, trace, rep, arm, st] for st in stages] for arm in (ref, alt))
            for x, y in zip(a, b):
                same += sum(v == y['results'][k] for k, v in x['results'].items())
                total += len(x['results'])
            delta = (throughput(b) / throughput(a) - 1) * 100
            ttft = b[-1]["ttft"] - a[-1]["ttft"]
            tpot = b[-1]["tpot"] - a[-1]["tpot"]
            phase = (throughput(b[-1:]) / throughput(a[-1:]) - 1) * 100
            diffs.append((delta, ttft, tpot, phase))
        row = tuple(map(median, zip(*diffs)))
        result.append(row)
        print(f"  {trace} output token/s change by round (%)",
              ", ".join(f"{d[0]:+.2f}" for d in diffs), f"median {row[0]:+.2f}%")
        print(f"    {stages[-1]}: TTFT P95 {row[1]:+.2f} ms, TPOT P95 {row[2]:+.2f} ms, "
              f"throughput {row[3]:+.2f}%")
    print(f"  full outputs matched {same}/{total}")
    return same, total, result


def main():
    if not __debug__:
        raise SystemExit("Verification requires assertions. Run without -O.")
    cells = audit()
    totals = {}
    print("study arm | writes reads read_ops compute throughput overread_tokens")
    for study, arm in sorted({(k[0], k[3]) for k in cells}):
        group = [v for k, v in cells.items() if (k[0], k[3]) == (study, arm)]
        totals[study, arm] = values = tuple(sum(c[f] for c in group)
                                        for f in ("stored", "read", "read_ops", "compute"))
        print(study, arm, *values, f"{throughput(group):.2f}", sum(c["overread"] for c in group))
    expected = {"admission": (298, 348, [.09, .81]), "promotion": (418, 464, [2.28, 3.24]),
                "read": (128, 140, [3.48, 2.77]), "combined": (416, 464, [1.77, -.07])}
    for study, (_, _, ref, alt) in CONFIG.items():
        same, total, pairs = compare(cells, study, ref, alt)
        assert (same, total, [round(row[0], 2) for row in pairs]) == expected[study]
    same, total, pairs = compare(cells, "promotion", "default", "promote")
    assert (same, total, [round(row[0], 2) for row in pairs]) == (415, 464, [-1.54, -.90])
    early = [sum(cell["stored"] for key, cell in cells.items()
                 if key[0] == "promotion" and key[3:] == (arm, "before"))
             for arm in ("window", "promote")]
    assert early == [10, 144]
    assert all(totals["promotion", arm][0] == 144 for arm in ("window", "promote"))
    print(f"\nBefore reset: {early[0]} -> {early[1]} of 144 writes")
    assert totals["read", "base"][1:] == (515, 81, 285556)
    assert totals["read", "all"][1:] == (144, 24, 285556)
    w0 = totals["admission", "default"][0]
    w1 = totals["admission", "write"][0]
    assert (w0, w1) == (2296, 42)
    print(f"\nAdmission: {w0} -> {w1} stored blocks, {(w1/w0-1)*100:+.2f}%")
    a, b = (totals["combined", arm] for arm in ("default", "merge"))
    assert a == (1853, 395, 66, 1036016) and b == (144, 144, 24, 1036016)
    old, new = sum(a[:2]), sum(b[:2])
    print(f"Combined: {old} -> {new} read+write blocks, {(new/old-1)*100:+.2f}%, "
          f"{(old-new)*72/1024:.2f} GiB less logical KV")
    print("Verified 192 timing windows, 5664 request records.")


if __name__ == "__main__":
    main()
