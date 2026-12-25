"""Export only numeric measurements from a fresh replay to a new directory."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from mix_plan import runs


def records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def save(path, rows):
    with path.open("x", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(root):
    plan = json.loads((root / "plan.json").read_bytes())
    assert plan["host_bytes"] == 10 * 1024**3 and plan["step_budget"] == 1024
    assert plan["block_bytes"] == 72 * 1024**2
    assert list(map(tuple, plan["runs"])) == list(runs("AB", 8))
    mp = (root / "mp.log").read_bytes()
    batches = defaultdict(list)
    for b in records(root / "batches.jsonl"):
        batches[b["label"]].extend(b["rows"])
    windows, requests, steps = [], [], []
    codes = defaultdict(dict)
    order = {}
    for index, (window, assignment) in enumerate(zip(
            records(root / "windows.jsonl"), runs("AB", 8), strict=True)):
        name, rep, policy = assignment
        label = f"{name}-{rep}-{policy}"
        assert label == window["label"] and window["clear"]["status"] == "ok"
        order[label] = index
        rows = batches.pop(label)
        assert len(rows) == window["requests"]
        log = mp[slice(*window["mp_range"])].decode(errors="replace")
        assert " ERROR:" not in log
        writes = sum(map(int, re.findall(r"Stored (\d+) of \d+ requested tokens", log)))
        reads = sum(map(int, re.findall(r"Retrieved (\d+) tokens", log)))
        v = window["observed"]
        windows.append(dict(order=index, label=label, writes=writes, reads=reads,
                            compute=int(v["local_compute"]), gpu=int(v["local_cache_hit"]),
                            host=int(v["external_kv_transfer"])))
        start = min(x["monotonic_start"] for x in rows)
        for r in rows:
            assert re.fullmatch(r"[0-9a-f]{64}", r["input_hash"])
            ref = r["input_hash"]
            events = r["events"]
            seq = tuple(token for _, tokens in events for token in tokens)
            assert len(seq) == r["usage"]["completion_tokens"] == 16
            code = codes[ref].setdefault(seq, len(codes[ref]))
            requests.append(dict(
                order=index, batch=int(r["batch"]), input_sha256=ref,
                length=int(r["input_tokens"]), quota=int(r["params"].get("lmcache.max_offload_tokens", 0)),
                start_ms=round((r["monotonic_start"] - start) * 1000, 6),
                elapsed_ms=round(r["e2e_ms"], 6), output_group=code,
                counts=" ".join(str(len(tokens)) for _, tokens in events),
                event_ms=" ".join(str(round(t, 6)) for t, _ in events)))
    assert not batches
    for row in records(root / "steps.jsonl"):
        if row["event"] != "done" or row["label"] == "warm":
            continue
        decode, work = set(row["decode"]), row["work"]
        steps.append(dict(order=order[row["label"]], seq=int(row["seq"]), decoding=len(decode),
                          progress=max(row["context_before"].values(), default=-1),
                          limit=int(row["preset"]), largest=max(
                              (n for rid, n in work.items() if rid not in decode), default=0),
                          total=sum(work.values()), emitted=sum(row["emitted"].values())))
    return dict(windows=windows, requests=requests, steps=steps)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit("usage: python export.py REPLAY_DIR NEW_TABLE_DIR")
    tables = collect(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    out.mkdir()
    for name, rows in tables.items():
        save(out / (name + ".csv"), rows)
        print(name, len(rows))
