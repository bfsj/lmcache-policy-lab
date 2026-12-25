"""Export relative event times from two independent runs. No prompt or model output."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from driver import inputs, key, order


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def indexed(root, role):
    rows = read(root / (role + "-timing.jsonl"))
    by_label = {r["label"]: r for r in rows}
    assert len(rows) == len(by_label)
    return by_label


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def events(row, size):
    assert row["usage"]["completion_tokens"] == size
    assert sum(len(ids) for _, ids in row["events"]) == size
    return [t for t, _ in row["events"]]


def outputs(row):
    return [token for _, ids in row["events"] for token in ids]


def check_transfer(meta, length, mode):
    assert meta["native_batch"] == 4
    assert meta["transfer_batch"] == (1 if mode == "single" else 4)
    assert meta["skip"] == 0 and meta["chunks"] * 512 == length
    assert meta["bytes"] == length * 147456
    width = 1 if mode == "single" else meta["chunks"]
    assert meta["path"] == [
        ["run_direct_transfer", i, i + width] for i in range(0, meta["chunks"], width)
    ]


def export_sse(root, out):
    plan = json.loads((root / "plan.json").read_bytes())
    assert not plan["trace"] and plan["rounds"] == 6
    records = read(root / "events.jsonl")
    seed = {(x["n"], x["r"]): x for x in records if x["kind"] == "seed"}
    pairs = {x["label"]: x for x in records if x["kind"] == "pair"}
    worker, mp = indexed(root, "worker"), indexed(root, "mp")
    labels = [
        f"b{n}-r{r}-{m}"
        for r in range(1, 7)
        for n in (4096, 16384)[:: 1 if r % 2 else -1]
        for m in order(r)
    ]
    assert len(seed) == 12 and len(records) == 48 and list(pairs) == labels
    assert worker.keys() == mp.keys() == pairs.keys()
    rows = []
    for label, row in pairs.items():
        n, r, m = row["n"], row["r"], row["mode"]
        assert label == f"b{n}-r{r}-{m}"
        assert worker[label]["mode"] == mp[label]["mode"] == m
        check_transfer(mp[label], n, m)
        assert row["prompt"] == seed[n, r]["prompt"] == key(inputs(n, r))
        assert row["active_prompt"] == key(inputs(256, r))
        assert seed[n, r]["sources"]["local_compute"] == n + 1
        assert row["src"] == dict(local_compute=258, local_cache_hit=0, external_kv_transfer=n)
        old, new = row["old"], row["new"]
        native = pairs[f"b{n}-r{r}-native"]
        t = events(old, 32)
        assert len(t) == 32
        # perf_counter for each request's own timestamps; paired wall clocks
        # only anchor B's submission relative to A.
        rows.append(
            dict(
                prefix=n,
                round=r,
                mode=m,
                restored=row["src"]["external_kv_transfer"],
                logical_bytes=mp[label]["bytes"],
                b_sent_ms=(new["start"] * 1e9 - old["start_ns"]) / 1e6,
                b_ttft_ms=events(new, 8)[0],
                a_e2e_ms=old["e2e_ms"],
                b_e2e_ms=new["e2e_ms"],
                a_same=int(outputs(old) == outputs(native["old"])),
                b_same=int(outputs(new) == outputs(native["new"])),
                b_same_seed=int(outputs(new) == outputs(seed[n, r]["row"])),
                **{f"a_{i + 1}_ms": v for i, v in enumerate(t)},
            )
        )
    save(out / "sse.csv", rows)


def read_trace(root, role, meta):
    pid, rc = map(int, (root / (role + ".done")).read_text().split())
    assert rc == 0 and all(row["pid"] == pid for row in meta.values())
    path = root / (role + ".tsv")
    stream = path.open("rt") if path.exists() else gzip.open(path.with_suffix(".tsv.gz"), "rt")
    items = []
    with stream:
        for line in stream:
            kind, start, end, gpu, _, size, copies, name = line.rstrip("\n").split("\t", 7)
            if role == "mp" and kind == "copy" and name == "1":
                symbol = "H2D"
            elif role == "worker" and kind == "kernel":
                symbol = name
            else:
                continue
            items.append((int(start), int(end), gpu, int(size), int(copies), symbol))
    return items


def export_cupti(root, out):
    plan = json.loads((root / "plan.json").read_bytes())
    assert plan["trace"] and plan["rounds"] == 1
    worker, mp = indexed(root, "worker"), indexed(root, "mp")
    assert len(mp) == 3 and mp.keys() == worker.keys()
    items = read_trace(root, "mp", mp) + read_trace(root, "worker", worker)
    windows, intervals, symbols = [], [], {"H2D": 0}
    devices = set()
    for label, meta in mp.items():
        mode = meta["mode"]
        assert label == f"b16384-r1-{mode}" and worker[label]["mode"] == mode
        check_transfer(meta, 16384, mode)
        start, end = worker[label]["start_ns"], worker[label]["observed_ns"]
        assert start <= meta["submitted_ns"] <= meta["returned_ns"] <= end
        windows.append(
            dict(
                mode=mode,
                observed_ns=end - start,
                submitted_ns=meta["submitted_ns"] - start,
                logical_bytes=meta["bytes"],
            )
        )
        for t, u, gpu, size, count, symbol in sorted(items):
            if start <= t < end:
                devices.add(gpu)
                intervals.append(
                    dict(
                        mode=mode,
                        start_ns=t - start,
                        end_ns=u - start,
                        symbol=symbols.setdefault(symbol, len(symbols)),
                        bytes=size,
                        copy_count=count,
                    )
                )
    assert len(devices) == 1
    save(out / "windows.csv", windows)
    save(out / "intervals.csv", intervals)
    save(out / "symbols.csv", [dict(symbol=i, name=s) for s, i in symbols.items()])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all integrity checks execute.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plain", type=Path)
    p.add_argument("profile", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    export_sse(a.plain, a.output)
    export_cupti(a.profile, a.output)
