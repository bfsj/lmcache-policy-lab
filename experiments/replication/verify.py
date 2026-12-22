"""Recheck earlier write and development runs with the same timing rules as the later runs."""
import csv
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from runpy import run_path
from statistics import median

HERE = Path(__file__).resolve().parent
common = run_path(str(HERE.parent / "verify.py"))
Budget, p95 = common["Budget"], common["p95"]


def read(path):
    with (HERE / path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def step_audit():
    limit = common["scheduler_rule"]()
    steps = read("late2/steps.csv")
    labels = [r["label"] for r in read("late2/rounds.csv")]
    assert list(dict.fromkeys(r["label"] for r in steps)) == labels
    assert len(steps) == len(set(s["step"] for s in steps)) == 13000
    changed = 0
    for s in steps:
        active = int(s["label"].split("-")[1]) > 4
        progress = int(s["max_context"])
        limit_now = limit(active, int(s["decoding"]), {} if progress < 0 else {"p": progress})
        assert limit_now == int(s["threshold"])
        assert 0 <= int(s["largest_prefill"]) <= int(s["total"]) <= 1024
        if limit_now == 384:
            assert int(s["largest_prefill"]) <= limit_now
            changed += 1
    assert changed == 549
    print(f"decode: selected 384 on {changed}/{len(steps)} steps")


def check(exp):
    writing = exp == "gpu15"
    schedule = common["write_runs" if writing else "decode_runs"]
    labels = [f"{k}-{rep}-{arm}" for k, rep, arm in schedule("AB", 4)]
    groups = defaultdict(list)
    for r in read(exp + "/requests.csv"):
        assert r["max_offload"] == ("" if r["label"].endswith("default") else str(Budget().tokens(8)))
        groups[r["label"]].append(r)
    choices = read(exp + "/rounds.csv")
    assert list(groups) == [c["label"] for c in choices] == labels
    result, identities = {}, {}
    totals = [Counter(), Counter()]
    fields = "local_compute local_cache_hit external_kv_transfer stored retrieved eviction_triggers merged stalls".split()
    for i, c in enumerate(choices):
        assert int(c["order"]) == i
        k, number, arm = c["label"].split("-")
        mode = int(arm == "quota" if writing else int(number) > 4)
        rows = groups[c["label"]]
        ids = [(r["batch"], r["sid"], r["turn"], r["input_tokens"], r["input_sha256"]) for r in rows]
        assert identities.setdefault(k, ids) == ids and len(set(ids)) == len(ids)
        metrics = common["measure"](rows, c)
        metrics["e2e"] = p95(float(r["e2e_ms"]) for r in rows)
        assert math.isclose(metrics["e2e"], float(c["e2e_ms_p95"]), abs_tol=1e-6)
        assert sum(n != "1" for r in rows for n in r["event_counts"].split()) == int(c["merged"])
        assert all(int(c[key]) % 512 == 0 for key in ("stored", "retrieved"))
        totals[mode].update({key: int(c[key]) for key in fields})
        result[k, (int(number) - 1) % 4 + 1, mode] = metrics, rows

    metrics = ("tps", "ttft_ms_p95", "tpot_ms_p95", "max_gap_ms_p95", "e2e")
    first = same = recovered = new = 0
    print("\n" + exp, "default -> quota" if writing else "preset -> late")
    for k in "AB":
        values = defaultdict(list)
        for j in range(1, 5):
            (a, left), (b, right) = [result[k, j, mode] for mode in (0, 1)]
            for key in metrics:
                values[key].append((a[key], b[key], 100 * (b[key] / a[key] - 1)))
            for x, y in zip(left, right):
                xo, yo = x["output_classes"], y["output_classes"]
                first += xo[0] == yo[0]
                same += xo == yo
                stalled = [common["timing"](r)[2] > 100 for r in (x, y)]
                recovered += stalled == [True, False]
                new += stalled == [False, True]
            print(f"{k}{j} TPOT-p95 {a['tpot_ms_p95']:.2f} -> {b['tpot_ms_p95']:.2f} ms, "
                  f"stalls {a['stalls']} -> {b['stalls']}")
        for key, v in values.items():
            old, updated, pct = (median(x) for x in zip(*v))
            print(f"{k} {key}: {old:.2f} -> {updated:.2f}, paired {pct:+.2f}%")
    for key in fields:
        print(key, totals[0][key], "->", totals[1][key])
    print(f"first {first}/304, full {same}/304, recovered {recovered}, new stalls {new}")
    assert (first, same) == (304, 287)
    if writing:
        assert [x["stored"] for x in totals] == [4350464, 791040]
        assert [x["local_compute"] for x in totals] == [4322488, 3410968]
        assert [x["retrieved"] for x in totals] == [38400, 835072]
        assert [x["external_kv_transfer"] for x in totals] == [37344, 782848]
    else:
        assert [x["stalls"] for x in totals] == [29, 5]
        assert (recovered, new) == (24, 0)
    return {x[-1] for ids in identities.values() for x in ids}


def offline():
    rows = read("offline/windows.csv")
    cases = {(r["start"], r["arm"]) for r in rows}
    assert len(rows) == len(cases) == 31 * 6
    assert all(int(r["prompt"]) == sum(int(r[k]) for k in ("gpu", "host", "compute")) for r in rows)
    groups = {arm: {r["start"]: r for r in rows if r["arm"] == arm}
              for arm in ("default", "quota")}
    baseline, quota = groups.values()
    assert baseline.keys() == quota.keys()
    for group in groups.values():
        assert sum(int(r["size"]) for r in group.values()) == 482
        assert sum(int(r["requests"]) for r in group.values()) == 1145
    for key in ("compute", "writes"):
        a, b = [sum(int(r[key]) for r in group.values()) for group in groups.values()]
        print(f"offline {key}: {a} -> {b}, {100*(b/a-1):+.2f}%")
    delta = [int(baseline[i]["compute"]) - int(quota[i]["compute"]) for i in baseline]
    assert sum(x > 0 for x in delta) == 30 and delta.count(0) == 1
    grid = read("offline/capacity.csv")
    assert len(grid) == 256
    keys = set()
    stats = defaultdict(list)
    for r in grid:
        n, device, host, cap = (int(r[k]) for k in ("slots", "device", "host", "cap"))
        budget = Budget(host_bytes=host * 72 * 1024**2)
        assert cap * 512 == budget.tokens(n)
        pressure = bool(budget.pressure_params(n, device, 24, 1))
        assert int(pressure) == int(r["pressure"])
        keys.add((r["model"], n, device, host))
        saved = 100 * (1 - int(r["quota"]) / int(r["default"]))
        assert math.isclose(saved, float(r["saved_pct"]), abs_tol=1e-8)
        stats[r["model"], pressure].append(saved)
    assert keys == set(product(("watermark", "full"), (1,2,4,6,8,10,12,16), (96,130,260,520), (71,142,284,568)))
    for key, v in sorted(stats.items()):
        print("offline pressure:", key, len(v), "configs, fewer/equal/more",
              sum(s > 0 for s in v), v.count(0), sum(s < 0 for s in v),
              f"median saved {median(v):.2f}% [{min(v):.2f}, {max(v):.2f}]")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    train = check("gpu15")
    dev = check("late2")
    assert len(train) == 76 and train == dev
    assert train == {r["input_sha256"] for r in common["rows"]("write", "requests")}
    assert train.isdisjoint(r["input_sha256"] for r in common["rows"]("decode", "requests"))
    step_audit()
    offline()
