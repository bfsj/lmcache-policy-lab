"""Independent verification from the raw probes, decisions and token ledgers."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from audit_load import check_logs, compare, timing, stats
from audit_pairs import audit
from budget_study import inputs, ORDERS, SHAPES, shape_order
from load_study import LENGTHS, request
from replay_first import cases


def lines(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def digest(ids):
    return sha256(json.dumps(ids).encode()).hexdigest()


def guard(root,study):
    env=json.loads((root/"plan.json").read_bytes())
    monitor=audit(root)
    assert env["gpu"]==monitor["gpu"] and env["study"]==study
    assert env["model"]=="Qwen3-4B" and env["versions"]["vllm"]=="0.32.0"
    samples=lines(root.with_suffix(".jsonl"))
    first=next(x["t"] for x in samples if x["phase"]=="run")
    logs=list(root.glob("*-engine.log"))
    assert len(logs)==1
    engine=logs[0].read_text(encoding="utf8",errors="replace")
    assert " ERROR " not in engine.split("send sigterm")[0]
    assert "--enforce-eager" in engine and "--dtype" in engine and "bfloat16" in engine
    assert ("--enable-prefix-caching" if study in ("native_control","paired_origin") else "--no-enable-prefix-caching") in engine
    if study=="native_control":
        assert "--kv-transfer-config" not in engine

    def stamp(r):
        assert first<=r["start"]<=r["end"]<=samples[-1]["t"]
    return env,monitor,stamp


def decision(post,alloc,transfers,key,mode,n):
    item=post.pop(key)
    assert item["mode"]==mode and item["available"]==n and item["local"]==0
    if mode=="budget":
        assert item["budget"]==1024 and item["chunk"]==512
        use=n if n>512 or item["work"]+n>1024 else 0
    else:
        use=n if mode=="read" or (mode=="threshold" and n>=1024) else 0
    assert item["accepted"]==alloc.pop(key)==use
    if use:
        transfers[use]+=1
    return item


def score(row,stamp):
    stamp(row)
    t=str(row["token"])
    assert t in row["top"] and len(row["top"])>=10
    assert abs(row["top"][t]-max(row["top"].values()))<1e-5


def replay(root,origin):
    env,monitor,stamp=guard(root,"first_difference")
    assert env["source_sha256"]==sha256(origin.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    post,alloc,actual,_=check_logs(root,"replay")
    transfers=Counter()
    primes=lines(root/"bursts.jsonl")
    assert len(primes)==4
    for p,n in zip(primes,LENGTHS):
        assert p["kind"]=="prime" and p["size"]==n and len(p["rows"])==8
        assert p["observed"]==dict(local_compute=8*(n+17),local_cache_hit=0,external_kv_transfer=0)
        for j,r in enumerate(p["rows"]):
            stamp(r)
            src=request("hit",-1,n,8,j,True)
            assert r["input_sha256"]==digest(src["token_ids"])
            decision(post,alloc,transfers,"read:"+r["id"],"read",0)
    results=[]
    records=lines(root/"replay.jsonl")
    assert len(records)==98
    for i,(c,entry) in enumerate(zip(cases(origin),records)):
        assert entry["digest"]==digest(c["ids"])
        assert all(entry[k]==v for k,v in c.items() if k!="ids")
        assert entry["source"]==dict(local_compute=4*len(c["ids"])-2*c["n"],
                local_cache_hit=0,external_kv_transfer=2*c["n"])
        order=["read","decline","decline","read"] if i%2==0 else ["decline","read","read","decline"]
        assert [r["mode"] for r in entry["rows"]]==order
        by={"read":[],"decline":[]}
        for j,r in enumerate(entry["rows"]):
            score(r,stamp)
            assert r["key"]==f"{order[j]}:{j}:{c['id']}"
            decision(post,alloc,transfers,r["key"],r["mode"],c["n"])
            by[r["mode"]].append(r)
        a,b=by["read"][0],by["decline"][0]
        def gap(u,v):
            return max(abs(r["top"][str(u)]-r["top"][str(v)]) for r in (a,b))
        same=all(x["token"]==y["token"] and x["top"]==y["top"] for x,y in by.values())
        results.append(dict(id=c["id"],step=c["step"],control=c["control"],repeat_exact=same,
                    original=[c["read"],c["decline"]],replayed=[a["token"],b["token"]],
                    original_pair_gap=gap(c["read"],c["decline"]),
                    replay_pair_gap=gap(a["token"],b["token"])))
    assert not post and not alloc and transfers==actual
    diffs=[r for r in results if not r["control"]]
    split=[r for r in diffs if len(set(r["replayed"]))>1]
    return dict(monitor=monitor,repeat_exact=sum(r["repeat_exact"] for r in results),
        disagreements=len(split),same_order=sum(r["original"]==r["replayed"] for r in diffs),
        reversed_order=sum(r["original"]==r["replayed"][::-1] for r in diffs),
        controls_unchanged=sum(r["control"] and r["original"]==r["replayed"] for r in results),
        previous_gap=stats(r["original_pair_gap"] for r in diffs),
        replayed_gap=stats(r["replay_pair_gap"] for r in split) if split else None,
        rows=results)


def native(root,origin,host):
    env,monitor,stamp=guard(root,"native_control")
    assert env["source_sha256"]==sha256(origin.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    primes=lines(root/"prime.jsonl")
    assert len(primes)==4
    for p,n in zip(primes,LENGTHS):
        assert p["n"]==n and len(p["rows"])==8
        assert p["source"]==dict(local_compute=8*(n+17),local_cache_hit=0,external_kv_transfer=0)
        for row in p["rows"]:
            stamp(row)
    original=lines(host/"replay.jsonl")
    data=lines(root/"native.jsonl")
    assert len(data)==196
    pairs=[]
    for i,(c,entry) in enumerate(zip(cases(origin),original)):
        routes={r["mode"]:r for r in entry["rows"]}
        check=dict(id=c["id"],control=c["control"])
        for j,(mode,old) in enumerate([("local","read"),("fresh","decline")]):
            sample=data[i+j*98]
            assert sample["id"]==entry["id"]==c["id"] and sample["digest"]==digest(c["ids"])
            hit=c["n"] if mode=="local" else 0
            assert sample["source"]==dict(local_cache_hit=hit,local_compute=len(c["ids"])-hit,external_kv_transfer=0)
            r=sample["row"]
            score(r,stamp)
            assert r["mode"]==mode and r["key"]==f"{mode}:0:{c['id']}"
            check[mode]=r["token"]
            check[old+"_matches"]=r["token"]==routes[old]["token"]
            check[old+"_scores_match"]=r["top"]==routes[old]["top"]
        pairs.append(check)
    return dict(monitor=monitor,rows=pairs,
        counts={k:sum(row[k] for row in pairs) for k in
                ("read_matches","decline_matches","read_scores_match","decline_scores_match")},
        native_differences=sum(p["local"]!=p["fresh"] for p in pairs))


def paired(root,origin):
    env,monitor,stamp=guard(root,"paired_origin")
    assert env["source_sha256"]==sha256(origin.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    post,alloc,actual,_=check_logs(root,"paired")
    transfers=Counter()
    primes=lines(root/"bursts.jsonl")
    assert len(primes)==4
    for n,entry in zip(LENGTHS,primes):
        assert entry["size"]==n and entry["kind"]=="prime" and len(entry["rows"])==8
        assert entry["observed"]==dict(local_compute=8*(n+17),local_cache_hit=0,external_kv_transfer=0)
        for j,r in enumerate(entry["rows"]):
            stamp(r)
            assert r["input_sha256"]==digest(request("hit",-1,n,8,j,True)["token_ids"])
            decision(post,alloc,transfers,"read:"+r["id"],"read",0)
    path=lines(root/"paired.jsonl")
    assert len(path)==294
    rows=[]
    for i,c in enumerate(cases(origin)):
        parts={}
        for j,mode in enumerate(("local","read","decline")):
            s=path[i+98*j]
            assert s["id"]==c["id"] and s["digest"]==digest(c["ids"])
            assert (s["reset_attempts"]==0 if mode=="local" else s["reset_attempts"]>=1)
            r=s["row"]
            assert r["mode"]==mode and r["key"]==f"{mode}:0:{c['id']}"
            score(r,stamp)
            if mode!="local":
                decision(post,alloc,transfers,r["key"],mode,c["n"])
            n=c["n"]
            assert s["source"]==dict(local_cache_hit=n if mode=="local" else 0,
                   external_kv_transfer=n if mode=="read" else 0,
                   local_compute=len(c["ids"])-(0 if mode=="decline" else n))
            parts[mode]=r
        x,y,z=[parts[k] for k in ("local","read","decline")]
        def margin(row):
            if y["token"]==z["token"]:
                return None
            vals=row["top"]
            return abs(vals[str(y["token"])]-vals[str(z["token"])])
        rows.append(dict(id=c["id"],control=c["control"],step=c["step"],
                   local=x["token"],host=y["token"],recompute=z["token"],
                   same_token=x["token"]==y["token"],same_top=x["top"]==y["top"],
                   host_gap=margin(y),recompute_gap=margin(z),
                   local_diverged=x["token"]!=z["token"],host_diverged=y["token"]!=z["token"]))
    assert transfers==actual and not post and not alloc
    differences=[p for p in rows if p["host_diverged"]]
    return dict(monitor=monitor,rows=rows,
          tied_on_either_path=sum(min(p["host_gap"],p["recompute_gap"])==0 for p in differences),
          max_gap=max((max(p["host_gap"],p["recompute_gap"]) for p in differences),default=None),
          counts={k:sum(x[k] for x in rows) for k in ("same_token","same_top","local_diverged","host_diverged")})



def budget(root):
    env,monitor,stamp=guard(root,"load_budget")
    assert env["tail"]==(17 if root.name=="tail-01" else 257)
    post,alloc,actual,_=check_logs(root,"budget")
    transfers=Counter()
    records=lines(root/"bursts.jsonl")
    expected=[(-1,8,k,"read") for k in (0,8)]+[(-2,8,4,a) for a in ORDERS[0]]
    for i in range(6):
        for shape in shape_order(i):
            for arm in ORDERS[(i+SHAPES.index(shape))%6]:
                expected.append((i,*shape,arm))
    assert len(records)==len(expected)
    groups={}
    counts=Counter()
    jobs=0
    for entry,tests in zip(records,expected):
        rep,width,short,arm=tests
        assert tests==tuple(entry[k] for k in ("rep","width","short","arm"))
        assert len(entry["rows"])==width
        seen=[]
        total=ext=0
        for r,(hit,src) in zip(entry["rows"],inputs(rep,width,short,env["tail"])):
            stamp(r)
            assert r["id"]==src["id"] and r["input_sha256"]==digest(src["token_ids"])
            assert r["usage"]["completion_tokens"]==src["max_tokens"]
            assert r["usage"]["prompt_tokens"]==len(src["token_ids"])
            total+=len(src["token_ids"])
            itm=decision(post,alloc,transfers,arm+":"+r["id"],arm,0 if rep==-1 else hit)
            assert 1<=itm["live"]<=width and itm["work"]>0
            ext+=itm["accepted"]
            if rep>=0 and arm=="budget" and hit==512:
                counts[width,short]+=int(not itm["accepted"])
            seen.append(timing(r))
        assert entry["observed"]==dict(local_compute=total-ext,local_cache_hit=0,external_kv_transfer=ext)
        if rep>=0:
            jobs+=width
            groups[rep,width,short,arm]=seen
    assert transfers==actual and not post and not alloc and jobs==522
    cells={}
    for w,s in SHAPES:
        cell=dict(skipped=counts[w,s],short_requests=s*6)
        for ref,alt in (("read","threshold"),("read","budget"),("threshold","budget")):
            cell[alt+"_minus_"+ref]=compare([[groups[i,w,s,k] for i in range(6)] for k in (ref,alt)])
        cells[f"{w}/{s}"]=cell
    return dict(monitor=monitor,tail=env["tail"],requests=jobs,cells=cells)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--write",action="store_true",help="save new reports to an empty destination")
    args=p.parse_args()
    root=args.root
    origin=root.parent/"20261215-load"/"hit-01"/"bursts.jsonl"
    records={"replay":replay(root/"replay-01",origin),"budget":budget(root/"budget-01"),
             "tail":budget(root/"tail-01"),
             "paired":paired(root/"paired-01",origin),
             "native":native(root/"native-01",origin,root/"replay-01")}
    assert len({d["monitor"]["gpu"] for d in records.values()})==1
    for name,data in records.items():
        path=root/(name+"-report.json")
        if args.write:
            with path.open("x",encoding="utf8") as f:
                json.dump(data,f,indent=2)
                f.write("\n")
        else:
            # JSON object keys are strings, including the first-difference token positions.
            assert json.loads(path.read_bytes())==json.loads(json.dumps(data)), f"{name} does not match"
        print("OK",name,data["monitor"]["run_samples"],"monitor samples")
        if name in ("budget","tail"):
            for k,c in data["cells"].items():
                print(k,c["skipped"],"/",c["short_requests"],"short hits recomputed")
                for contrast,value in c.items():
                    if "_minus_" in contrast:
                        print(contrast,*(f"{key}={value[key]['paired_median']:+.2f} ({value[key]['wins']}/6)"
                            for key in ("ttft_ms","tpot_ms","last_ms")))
        else:
            print({k:v for k,v in data.items() if k not in ("rows","monitor")})
