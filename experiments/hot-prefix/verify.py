"""Decompose the combined ToolAgent experiment using the original public audit."""
from pathlib import Path
import runpy
from statistics import median

MOON = Path(__file__).resolve().parents[1] / "mooncake"
ARMS = ("default", "promote", "merge2k", "merge")


def run():
    # Reuse the phase audit so that all counters, outputs and durations come
    # from the same request IDs; do not mix in the separate read-only replay.
    source = runpy.run_path(str(MOON / "verify.py"))
    cells = source["audit"]()
    throughput = source["throughput"]
    totals = {}
    for arm in ARMS:
        group = [c for k, c in cells.items() if k[0] == "combined" and k[3] == arm]
        assert len(group) == 16 and sum(len(c["results"]) for c in group) == 464
        totals[arm] = tuple(sum(c[k] for c in group) for k in ("stored", "read", "read_ops"))
    assert totals == {"default":(1853, 395, 66), "promote":(144, 450, 72),
                      "merge2k":(144, 196, 76), "merge":(144, 144, 24)}
    print("Strategy: writes, reads (512-token blocks), read operations")
    for arm in ARMS:
        print(arm, *totals[arm])
    print("Post-reset reads per round (default, promote, merge2k, merge)")
    for trace in ("half", "late"):
        rows = []
        for rep in range(1, 5):
            phases = {a: [cells["combined", trace, rep, a, stage]
                          for stage in ("before", "after")] for a in ARMS}
            assert all(p[0]["read"] == 0 for p in phases.values())
            assert phases["merge"][1]["read"] == 18
            base = throughput(phases["default"])
            change = 100 * (throughput(phases["merge"]) / base - 1)
            rows.append(change)
            print(trace, rep, *(p[1]["read"] for p in phases.values()), f"{change:+.2f}% combined TPS")
        assert round(median(rows), 2) == {"half":1.77, "late":-.07}[trace]
    before, after = (sum(totals[a][:2]) for a in ("default", "merge"))
    print(f"Read+write blocks: {before} -> {after} ({(after/before-1)*100:+.2f}%)")
    print(f"Read reduction vs promotion: {(1-totals['merge'][1]/totals['promote'][1])*100:.2f}%")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification")
    run()
