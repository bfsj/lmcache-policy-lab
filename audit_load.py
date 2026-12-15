"""Recompute all throughput-independent TTFT / TPOT comparisons from raw bursts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

from audit_pairs import audit
from load_study import request, expected, design, LENGTHS, ROUNDS, WIDTHS
from mixed_study import ARMS, ORDERS, examples


def check(condition, why):
    if not condition:
        raise ValueError(why)


def stats(seq):
    data = sorted(seq)
    return dict(n=len(data), p50=median(data), p95=data[math.ceil(.95*len(data))-1],
                minimum=data[0],maximum=data[-1])


def timing(row):
    events = row["events"]
    count = row["usage"]["completion_tokens"]
    times = [e[0] for e in events]
    ids = [v for _,batch in events for v in batch]
    check(len(events)>=2 and len(ids)==count and all(batch for _,batch in events), "Incomplete token stream")
    check(times==sorted(times) and all(0<=t<=row["e2e_ms"] for t in times), "Bad event time")
    return dict(ttft_ms=times[0]+row["prep_ms"],tpot_ms=(times[-1]-times[0])/(count-1),
                last_ms=times[-1]+row["prep_ms"],scheduled_ttft_ms=times[0]+row["lag_ms"],
                merged_events=sum(len(batch)>1 for _,batch in events),first_merged=len(events[0][1])>1,ids=ids)


def check_logs(root,study):
    pending = {}
    allocated = defaultdict(int)
    transfers = Counter()
    gate = []
    servers = list(root.glob("*-engine.log"))
    check(len(servers)==(6 if study=="branch" else 1),"Missing engine log")
    for engine in servers:
        text = engine.read_text(encoding="utf8", errors="replace")
        check(" ERROR " not in text.split("send sigterm")[0],"Engine reported error before shutdown")
        mp = engine.with_name(engine.name.replace("-engine.log","-mp.log")).read_text(encoding="utf8", errors="replace")
        check(" ERROR:" not in mp and "stays on the torch baseline" not in mp,"MP error or torch fallback")
        transfers.update(map(int,re.findall(r"Retrieved (\d+) tokens",mp)))
        for line in text.splitlines():
            if "POST_HIT " in line:
                event = json.loads(line.split("POST_HIT ",1)[1])
                check(event["key"] not in pending, "Duplicate lookup")
                pending[event["key"]]=event
            if "ALLOCATED " in line:
                event = json.loads(line.split("ALLOCATED ",1)[1])
                allocated[event["key"]]+=event["external"]
        if "-gate-" in engine.name:
            calls=[json.loads(line.split("LOOKUP_DECISIONS ",1)[1]) for line in mp.splitlines()
                   if "LOOKUP_DECISIONS " in line]
            check(calls and calls[-1]=={"unseen":86}, "New branches did not all trigger gate")
            gate.append(calls[-1])
    return pending,allocated,transfers,gate


def compare(data):
    ref,candidate = data
    a = [r for burst in ref for r in burst]
    b = [r for burst in candidate for r in burst]
    check(len(a)==len(b),"Unbalanced arms")
    first_difference=Counter()
    for x,y in zip(a,b):
        check(len(x["ids"])==len(y["ids"]), "Output lengths differ")
        for pos,(left,right) in enumerate(zip(x["ids"],y["ids"]),1):
            if left!=right:
                first_difference[pos]+=1
                break
    out={"pairs":len(a),"same_ids":len(a)-sum(first_difference.values()),
         "first_difference":dict(sorted(first_difference.items()))}
    for metric in ("ttft_ms","tpot_ms","last_ms","scheduled_ttft_ms"):
        delta=[median(x[metric] for x in alt)-median(x[metric] for x in base)
               for base,alt in zip(ref,candidate)]
        out[metric]=dict(reference=stats(x[metric] for x in a),candidate=stats(x[metric] for x in b),
                         round_median_deltas=delta, paired_median=median(delta), wins=sum(d<0 for d in delta))
    return out


def mixed_breakdown(group):
    """Pair the exact same prompt across arms, preserving who gained and who waited."""
    paired=defaultdict(list)
    for i in range(ROUNDS):
        for j,(n,req) in enumerate(examples(i)):
            ref=group[i,"read"][j]
            alt=group[i,"threshold"][j]
            row=dict(request=req["id"],hit=n,
                     **{k:alt[k]-ref[k] for k in ("ttft_ms","tpot_ms","last_ms","scheduled_ttft_ms")})
            paired["all"].append(row)
            paired["512" if n==512 else "1024_plus"].append(row)
    result={}
    for name,rows in paired.items():
        result[name]={k:dict(median=median(r[k] for r in rows),wins=sum(r[k]<0 for r in rows),
                             pairs=len(rows))
                      for k in ("ttft_ms","tpot_ms","last_ms","scheduled_ttft_ms")}
    return dict(threshold_minus_read=result,pairs=paired["all"])


def analyze(root):
    gpu = audit(root)
    plan=json.loads((root/"plan.json").read_bytes())
    study=plan["study"]
    check(not plan.get("smoke") and plan["rounds"]==6 and gpu["gpu"]==plan["gpu"],"Wrong plan")
    post,alloc,read,gate=check_logs(root,study)
    stamps = [json.loads(x) for x in root.with_suffix(".jsonl").read_bytes().splitlines()]
    start,end = next(x["t"] for x in stamps if x["phase"]=="run"),stamps[-1]["t"]
    records=[json.loads(line) for line in (root/"bursts.jsonl").read_bytes().splitlines()]
    groups=defaultdict(dict)
    delays,spread=[],[]
    reqs,merged,first=0,0,0
    physical=Counter()
    order=defaultdict(list)
    for entry in records:
        rep,arm,size,width,kind=(entry[k] for k in ("rep","arm","size","width","kind"))
        check(study==entry["study"] and len(entry["rows"])==width,"Bad burst")
        if study=="mixed":
            targets=list(examples(rep))
            wanted=sum(n for n,_ in targets if rep!=-1 and (arm=="read" or (arm=="threshold" and n>=1024)))
            need=dict(local_cache_hit=0,local_compute=sum(len(t["token_ids"]) for _,t in targets)-wanted,
                      external_kv_transfer=wanted)
        else:
            targets=[(size,request(study,rep,size,width,j,kind=="prime")) for j in range(width)]
            need=expected(study,kind,arm,size,width)
        check({k:entry['after'][k]-entry['before'][k] for k in need}==entry['observed']==need,
              "Prompt source counters disagree")
        samples=[]
        for row,(n,req) in zip(entry["rows"],targets):
            check(start<=row["start"]<=row["end"]<=end, "Time outside monitor")
            check(row["id"]==req["id"] and row["usage"]["completion_tokens"]==req["max_tokens"]
                  and row["usage"]["prompt_tokens"]==row["input_tokens"]==len(req["token_ids"])
                  and row["input_sha256"]==sha256(json.dumps(req["token_ids"]).encode()).hexdigest(),"Input mismatch")
            if study!="branch":
                key=arm+":"+row["id"]
                result=post.pop(key)
                hit=0 if kind=="prime" else n
                accepted=hit if arm=="read" or (arm=="threshold" and hit>=1024) else 0
                check(result["mode"]==arm and result["available"]==hit and result["local"]==0
                      and result["accepted"]==alloc.pop(key)==accepted,"Lookup did not match transfer")
                if accepted:
                    physical[accepted]+=1
            samples.append(timing(row))
        if kind!="measure":
            continue
        order[rep,size,width].append(arm)
        reqs+=len(samples)
        merged+=sum(x['merged_events'] for x in samples)
        first+=sum(x['first_merged'] for x in samples)
        delays.extend(r['lag_ms'] for r in entry["rows"])
        sent=[r['start'] for r in entry["rows"]]
        spread.append(1000*(max(sent)-min(sent)))
        check((rep,arm) not in groups[size,width],"Duplicate arm")
        groups[size,width][rep,arm]=samples
    check(not post and not alloc and physical==read,"Unexpected prefetch or transfer")
    check(len(gate)==(3 if study=="branch" else 0),"Missing gate logs")
    cells={}
    keys={(0,8)} if study=="mixed" else {(n,w) for _,n,w in design(study)}
    check(set(groups)==keys, "Missing cell")
    for size,width in sorted(keys):
        group=groups[size,width]
        arms={"hit":("decline","read"),"branch":("default","gate"),"mixed":ARMS}[study]
        check(set(group)=={(i,a) for i in range(ROUNDS) for a in arms},"Missing pair")
        for i in range(ROUNDS):
            if study=="mixed":
                desired=ORDERS[i]
            elif study=="hit":
                desired=("read","decline") if (i+LENGTHS.index(size)+WIDTHS.index(width))%2==0 else ("decline","read")
            else:
                desired=("default","gate") if i//2%2==0 else ("gate","default")
            check(tuple(order[i,size,width])==desired,"Arm order changed")
        cell={}
        for ref,alt in [(arms[0],a) for a in arms[1:]]:
            cell[alt+"_minus_"+ref]=compare([[group[i,a] for i in range(ROUNDS)] for a in (ref,alt)])
        cells[str(size)+"/"+str(width)]=cell
    return dict(study=study,requests=reqs,merged_events=merged,first_merged=first,send_lag_ms=stats(delays),
                burst_spread_ms=stats(spread),monitor=gpu,transfers_including_warmups=dict(physical),
                plugin_counts=gate,cells=cells,
                mixed_requests=mixed_breakdown(groups[0,8]) if study=="mixed" else None)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--check",type=Path)
    args=p.parse_args()
    data=json.dumps(analyze(args.root),indent=2)
    if args.check:
        check(json.loads(data)==json.loads(args.check.read_bytes()),"Report differs")
        print("OK",args.root.name,"GPU, timestamps, source counters, decisions, paired records and timings")
    else:
        print(data)
