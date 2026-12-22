"""Replay utilities extracted from the original service drivers."""
import asyncio
import gzip
import hashlib
from hashlib import sha256
import json
from pathlib import Path
import random
import time
import urllib.request

from gpu_pairs import metrics
from runtime import complete, metadata

HERE = Path(__file__).resolve().parents[3]
BLOCK = 512
SUFFIX = 129
LENGTHS = (512, 1024, 2048)


def dataset(root, name, meta, download):
    path = root / (name + "_trace.jsonl.gz")
    if download and not path.exists():
        raw = urllib.request.urlopen(meta["url"], timeout=60).read()
        if hashlib.sha256(raw).hexdigest() != meta["source_sha256"]:
            raise ValueError("Upstream source SHA256 mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(raw, mtime=0))
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != meta["source_sha256"]:
        raise ValueError("Local file failed SHA256 check")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != meta["requests"]:
        raise ValueError("Invalid request count")
    return sorted(rows, key=lambda row: row["timestamp"])


def tokens(seed,n):
    return random.Random(seed).choices(range(500,45000),k=n)


def profiles(data):
    meta=json.loads((HERE/"traces.json").read_bytes())
    for name,source in meta.items():
        records=dataset(data,name,source,False)
        def input_ok(r):
            return r["input_length"]-SUFFIX in range(min(LENGTHS),max(LENGTHS)+1,BLOCK)
        def output_ok(r):
            return 2<=r["output_length"]<=32
        starts=[j for j,r in enumerate(records) if not j or
                r["timestamp"]!=records[j-1]["timestamp"]]+[len(records)]
        best=0
        for i,a in enumerate(starts[:-3]):
            for j in range(i+3,len(starts)):
                b=starts[j]
                if b-a>64:
                    break
                if b-a<24 or b-a<=best:
                    continue
                rows=records[a:b]
                sizes=sorted((r["input_length"]+r["output_length"] for r in rows),reverse=True)
                if (max(sizes)<=24576 and sum(sizes[:4])<=62000 and
                        min(r["output_length"] for r in rows)>=2):
                    best=b-a
                    selected=dict(begin=a,end=b,cohorts=j-i,largest=sizes[0],top4=sum(sizes[:4]))
        if not best:
            raise ValueError("No complete cohorts fit")
        window=records[selected["begin"]:selected["end"]]
        info=dict(**source,**selected,input_ok=sum(map(input_ok,records)),
                  output_ok=sum(map(output_ok,records)),
                  joint=sum(input_ok(r) and output_ok(r) for r in records),
                  span_ms=window[-1]["timestamp"]-window[0]["timestamp"])
        yield name,info,window


def prompt(name,index,r):
    ids=[]
    for h in r["hash_ids"]:
        ids.extend(tokens(f"fast25/{name}/{h}",BLOCK))
    if len(ids)<r["input_length"]:
        raise ValueError("Incomplete block chain")
    return dict(id=f"moon/{name}/{index}",token_ids=ids[:r["input_length"]],
                max_tokens=r["output_length"])


async def clear_local(s,url):
    # One request at a time. No in-flight requests are cancelled by this reset.
    for trial in range(30):
        async with s.post(url+"/reset_prefix_cache?reset_external=false&reset_running_requests=false") as r:
            r.raise_for_status()
            if (await r.json())["success"]:
                return trial+1
        await asyncio.sleep(.1)
    raise RuntimeError("GPU prefix cache still in use")


async def sources(s,url,before,total):
    for _ in range(120):
        current=await metrics(s,url)
        change={k:current[k]-before[k] for k in before}
        if sum(change.values())>=total:
            return change
        await asyncio.sleep(.04)
    raise ValueError("Metrics lagged")


async def send(s,url,req,when,key,mode,namespace):
    cfg={"lmcache.lab.id":key,"lmcache.lab.mode":mode}
    row=await complete(s,url,req,when,dict(kv_transfer_params=cfg,cache_salt=namespace))
    row.update(prep_ms=0,input_sha256=sha256(json.dumps(req["token_ids"]).encode()).hexdigest())
    return row


def settings(model):
    return dict(**metadata(model),budget=1024,host_gb=10,context=24576,seqs=4)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Fetch and validate FAST25 public traces')
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    for name, meta in json.loads((HERE / 'traces.json').read_bytes()).items():
        print(name, len(dataset(args.data, name, meta, True)))
