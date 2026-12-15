"""Check workload, token-source accounting and paired TTFT on archived LMCache runs."""
import argparse
import re
from gpu_pairs import ARMS, examples
import json
from pathlib import Path
from statistics import median


def audit(root):
    if not __debug__:
        raise RuntimeError("Run without -O for evidence checks")
    samples = [json.loads(line) for line in root.with_suffix(".jsonl").read_bytes().splitlines()]
    baseline = [x for x in samples if x["phase"]=="baseline"]
    run = [x for x in samples if x["phase"]=="run"]
    assert samples[-1]['phase']=='end'
    assert len({x['gpu'] for x in samples})==1
    last_bad = max((i for i,x in enumerate(baseline) if x['external'] or x['util'] != 0 or x['used_bytes'] >= 1024**3),default=-1)
    clean = baseline[last_bad+1:]
    assert len(clean)>1 and clean[-1]['t'] - clean[0]['t'] >= 15
    assert not any(x["external"] for x in run+[samples[-1]])
    assert not samples[-1]["processes"]
    for p in root.glob('*.json'):
        if p.name.startswith(('plan','audit','summary')):continue
        rows=json.loads(p.read_bytes())
        if not isinstance(rows,list) or not rows or 'start' not in rows[0]:continue
        for r in rows:
            assert run[0]['t']<=r['start']<=r['end']<=samples[-1]['t']
    gaps=[b['t']-a['t'] for a,b in zip(run,run[1:])]
    return dict(gpu=samples[0]['gpu'],device=samples[0]['device'],baseline_samples=len(baseline),clean_s=round(clean[-1]['t']-clean[0]['t'],2),
        run_samples=len(run),start=samples[0]['utc'],end=samples[-1]['utc'],duration_s=round(samples[-1]['t']-samples[0]['t'],2),
        interval_ms=round(median(gaps)*1000,1),max_interval_ms=round(max(gaps)*1000,1),
        peak_gpu_mem_MiB=round(max(x['used_bytes'] for x in run)/2**20,1),pids=sorted({pid for x in run for pid in x['processes']}),foreign_samples=sum(bool(x['external']) for x in run))

def trials(root):
    def require(statement, why):
        if not statement:
            raise ValueError(why)

    monitor = audit(root)
    plan = json.loads((root/"plan.json").read_bytes())
    local = plan["local"]
    require(not plan["smoke"],"Smoke run")
    results, counters = [], []
    for i in range(3):
        arms = {k:json.loads((root/f"{i}-{k}.json").read_bytes()) for k in ARMS}
        log = (root/f"{i}-residual-mp.log").read_text(encoding="utf8",errors="replace")
        decisions = [json.loads(s.split("LOOKUP_DECISIONS ",1)[1]) for s in log.splitlines()
                     if "LOOKUP_DECISIONS " in s]
        require(decisions, "No policy activity observed")
        expected={"unseen":6} if local else {"unseen":3,"probe":3}
        require(decisions[-1]==expected, f"Expected {expected}, got {decisions[-1]}")
        counters.append(decisions[-1])
        for arm in ARMS:
            log = (root/f"{i}-{arm}-mp.log").read_text(encoding="utf8", errors="replace")
            require(" ERROR:" not in log, "LMCache error")
            require("stays on the torch baseline" not in log, "Fallback backend")
            lengths = [int(s) for s in re.findall(r"Retrieved (\d+) tokens",log)]
            require(lengths == ([] if local or arm=="recompute" else [512,1024,2048]),
                    f"LMCache transfer mismatch: {lengths}")
        require(all(len(a)==6 for a in arms.values()),"Missing requests")
        targets = [(size,kind,ids) for size in (1,2,4) for kind,ids in examples(size,i,local)]
        for j,(size,kind,ids) in enumerate(targets):
            tokens, ttft = {}, {}
            for k,rows in arms.items():
                row = rows[j]
                require(row["id"]==f"{i}-{kind}-{size}" and row["input_tokens"]==len(ids),"Workload mismatch")
                tokens[k] = [t for _,ev in row["events"] for t in ev]
                require(len(tokens[k])==row["usage"]["completion_tokens"]==8,"Incomplete output")
                ttft[k] = row["events"][0][0]+row["client_prep_ms"]
                require(ttft[k]==row["ttft_ms"],"Time accounting")
                ext = 512*size if kind=="repeat" and k!="recompute" else 0
                gpu = 512 if kind=="branch" else 0
                require(row["sources"]==dict(local_compute=len(ids)-gpu-ext,local_cache_hit=gpu,
                                             external_kv_transfer=ext),"Source mismatch")
            results.append(dict(trial=i,kind=kind,size=size,
                same_default=tokens["default"]==tokens["residual"],
                same_recompute=tokens["default"]==tokens["recompute"], ttft=ttft,
                delta_vs_default=ttft["residual"]-ttft["default"],
                default_vs_recompute=ttft["default"]-ttft["recompute"]))
    return dict(monitor=monitor, counters=counters, measurements=results)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--check",type=Path)
    args = p.parse_args()
    result = trials(args.root)
    if args.check:
        if result != json.loads(args.check.read_bytes()):
            raise SystemExit("GPU report differs")
        print("OK 3 trials, 54 requests, token sources, plugin decisions and GPU admission")
    else:
        print(json.dumps(result,indent=2))
