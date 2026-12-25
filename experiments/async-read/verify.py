"""Recompute HTTP latencies and device interval intersections independently."""

import argparse
import csv
import math
import re
from pathlib import Path
from statistics import median

from driver import ARMS, order

HERE = Path(__file__).resolve().parent
MATH = re.compile("gemm|gemv|cutlass|flash_fwd|attention|triton_paged|paged_attn", re.I)
SIZES = (4096, 16384)
ROUNDS = range(1, 7)
KV_BYTES = 2 * 36 * 8 * 128 * 2  # K and V, layers, KV heads, head dim, BF16


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def union(intervals):
    spans = []
    for start, end in sorted(intervals):
        assert end >= start
        if not spans or spans[-1][1] < start:
            spans.append([start, end])
        else:
            spans[-1][1] = max(end, spans[-1][1])
    return spans


def duration(intervals):
    return sum(end - start for start, end in union(intervals))


def intersection(copies, kernels):
    # |A intersection B| = |A| + |B| - |A union B|. Work in integer ns.
    return duration(copies) + duration(kernels) - duration(copies + kernels)


def stream(root, archived):
    rows = read(root / "sse.csv")
    expected = [(n, r, m) for r in ROUNDS for n in SIZES[:: 1 if r % 2 else -1] for m in order(r)]
    assert [(int(d["prefix"]), int(d["round"]), d["mode"]) for d in rows] == expected
    series = {}
    for (n, r, m), row in zip(expected, rows):
        assert int(row["restored"]) == n and int(row["logical_bytes"]) == KV_BYTES * n
        times = [float(row[f"a_{i}_ms"]) for i in range(1, 33)]
        gaps = [y - x for x, y in zip(times, times[1:])]
        insert = float(row["b_sent_ms"])
        ttft = float(row["b_ttft_ms"])
        a_end, b_end = float(row["a_e2e_ms"]), float(row["b_e2e_ms"])
        assert all(math.isfinite(x) for x in times + [insert, ttft, a_end, b_end])
        assert min(gaps) > 0 and 0 < times[0] < times[-1] <= a_end
        assert times[3] - 0.01 <= insert < times[-1] and 0 < ttft <= b_end
        flags = tuple(int(row[k]) for k in ("a_same", "b_same", "b_same_seed"))
        assert set(flags) <= {0, 1} and (m != "native" or flags[:2] == (1, 1))
        series[n, r, m] = (max(gaps), ttft, max(a_end, insert + b_end), *flags)
    for n in SIZES:
        for mode in ARMS:
            cols = list(zip(*(series[n, r, mode] for r in ROUNDS)))
            print(
                n,
                mode,
                "A max gap, B TTFT, pair E2E (median ms):",
                *(f"{median(values):.2f}" for values in cols[:3]),
                "A/B vs native, B vs seed (out of 6):",
                *(sum(v) for v in cols[3:]),
            )
        for first, second in [("native", "serial"), ("single", "native")]:
            diffs = [
                [series[n, r, first][i] - series[n, r, second][i] for r in ROUNDS] for i in range(3)
            ]
            print(
                f"{first} minus {second}, ms (median [min, max]):",
                *(f"{median(v):+.3f} [{min(v):+.3f}, {max(v):+.3f}]" for v in diffs),
            )
            if archived and n == 16384:
                gap = median(diffs[0])
                if first == "native":
                    assert round(gap, 1) == -96.5 and max(diffs[0]) < 0
                    assert round(median(diffs[1]), 2) == 20.04
                else:
                    assert round(gap, 2) == -0.36 and min(diffs[0]) < 0 < max(diffs[0])


def timeline(root, archived):
    assert intersection([(1, 5), (3, 10), (12, 14)], [(2, 6), (3, 14)]) == 10
    assert intersection([(1, 5)], [(5, 9)]) == 0
    assert intersection([(1, 5)], []) == 0
    names = {int(s["symbol"]): s["name"] for s in read(root / "symbols.csv")}
    assert names[0] == "H2D"
    windows = read(root / "windows.csv")
    assert [w["mode"] for w in windows] == list(order(1))
    intervals = read(root / "intervals.csv")
    assert {x["mode"] for x in intervals} == set(ARMS)
    for w in windows:
        mode = w["mode"]
        submitted, observed = int(w["submitted_ns"]), int(w["observed_ns"])
        assert 0 <= submitted < observed
        h2d, worker, math_kernels = [], [], []
        payload = auxiliary = copies = 0
        for row in intervals:
            if row["mode"] != mode:
                continue
            start, end = int(row["start_ns"]), int(row["end_ns"])
            assert 0 <= start < observed and end >= start
            name = names[int(row["symbol"])]
            size, count = int(row["bytes"]), int(row["copy_count"])
            if name != "H2D":
                assert size == count == 0
                worker.append((start, end))
                if MATH.search(name):
                    math_kernels.append((start, end))
            elif size < 32768:
                auxiliary += size
            else:
                assert submitted - 1_000_000 <= start and end <= observed + 1_000_000
                h2d.append((start, end))
                payload += size
                copies += count
        assert payload == int(w["logical_bytes"]) == 16384 * KV_BYTES, "incomplete H2D trace"
        active = duration(h2d)
        overlap = intersection(h2d, math_kernels)
        upper = intersection(h2d, worker)
        assert 0 <= overlap <= upper <= active
        if archived:
            assert (len(h2d), copies, auxiliary) == (32, 36864, 8192)
            assert overlap == dict(serial=0, native=29526786, single=33884063)[mode]
            assert len(math_kernels) == (0 if mode == "serial" else 868)
        print(
            mode,
            f"{len(h2d)} H2D batches, {payload // 2**20} MiB, {copies} copies,",
            f"H2D {active / 1e6:.6f} ms, overlap with selected kernels {overlap / 1e6:.6f} ms,",
            f"with all worker kernels {upper / 1e6:.6f} ms",
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so all integrity checks execute.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="Independent rerun, no archived performance targets"
    )
    args = parser.parse_args()
    root = args.input or HERE / "evidence"
    stream(root, args.input is None)
    timeline(root, args.input is None)
