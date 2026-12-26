"""Extract redacted per-event timings and anonymous scheduler allocations."""
import argparse
import csv
import gzip
import io
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "bench")]
import export
import aggregate_plan as policy


def sensitivity(names, rounds):
    assert (names, rounds) == ("AB", 8)
    for i in (1, 2):
        for g in "AB":
            order = [(g, i, "default"), (g, i, "quota"), (g, i + 4, "quota")]
            yield from order if (i == 1) == (g == "A") else reversed(order)


def steps(src, order):
    for r in export.records(src / "steps.jsonl"):
        if r["event"] != "done" or r["label"] == "warm":
            continue
        assert r["policy"] == policy.tag(r["label"])
        decode = set(r["decode"])
        work = r["work"]
        before = r["context_before"]
        assert len(decode) + len(before) == r["running"]
        row = dict(order=order[r["label"]], seq=int(r["seq"]), decode=len(decode),
                   candidates=len(before) + int(r["waiting"]),
                   progress=max(before.values(), default=-1), preset=int(r["preset"]),
                   cap=int(r["input_ceiling"]), limit=int(r["total_limit"]),
                   # Only the sizes and phase of each selected request are public.
                   parts=" ".join(f"{int(size)}{'d' if rid in decode else 'p'}"
                                  for rid, size in work.items()),
                   preemptions=len(r["preempted"]), emitted=sum(r["emitted"].values()))
        yield row


def save(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    with path.open("xb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        z.write(stream.getvalue().encode("ascii"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    export.runs = sensitivity if args.sensitivity else policy.runs
    tables = export.collect(args.source)
    order = {x["label"]: int(x["order"]) for x in tables["windows"]}
    rows = list(steps(args.source, order))
    assert len(rows) == len(tables["steps"])
    for raw, flat in zip(rows, tables["steps"], strict=True):
        assert sum(int(n[:-1]) for n in raw["parts"].split()) == flat["total"]
        assert all(raw[k] == flat[k] for k in ("order", "seq", "emitted"))
    args.destination.mkdir(parents=True)
    export.save(args.destination / "windows.csv", tables["windows"])
    save(args.destination / "requests.csv.gz", tables["requests"])
    save(args.destination / "allocations.csv.gz", rows)


if __name__ == "__main__":
    main()
