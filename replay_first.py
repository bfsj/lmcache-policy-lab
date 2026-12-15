"""Force the common history from the first disagreement and score one step."""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import time

from gpu_pairs import metrics
from load_study import LENGTHS, burst, request
from runtime import complete, free_port, metadata, save, service, vllm_args
from server import start


def cases(path):
    streams = {}
    for entry in map(json.loads, path.read_bytes().splitlines()):
        if entry["kind"]!="measure":
            continue
        for j,row in enumerate(entry["rows"]):
            req=request("hit",entry["rep"],entry["size"],entry["width"],j)
            assert sha256(json.dumps(req["token_ids"]).encode()).hexdigest()==row["input_sha256"]
            assert row["id"]==req["id"]
            streams.setdefault(row["id"],{})[entry["arm"]]=[v for _,ids in row["events"] for v in ids]
    assert len(streams)==312
    controls=Counter()
    result=[]
    for k,value in sorted(streams.items()):
        _,rep,n,w,j=k.split("/")
        rep,n,w,j=map(int,(rep,n,w,j))
        a,b=value["read"],value["decline"]
        assert len(a)==len(b)==32
        pos=next((i for i in range(32) if a[i]!=b[i]),None)
        if pos is None:
            # First two matching pairs per shape, at the first and 16th steps.
            if controls[n,w]>=2:
                continue
            pos=15*controls[n,w]
            controls[n,w]+=1
        original=request("hit",rep,n,w,j)["token_ids"]
        result.append(dict(id=k,n=n,step=pos+1,read=a[pos],decline=b[pos],
                           ids=original+a[:pos],control=a==b))
    assert len(result)==98 and sum(controls.values())==24
    random.Random(917).shuffle(result)
    return result


async def sources(s,url,before,total):
    for _ in range(120):
        current=await metrics(s,url)
        change={k:current[k]-before[k] for k in before}
        if sum(change.values())>=total:
            return change
        await asyncio.sleep(.04)
    raise ValueError("Metrics lagged")


async def one(s,url,c,mode,trial):
    key=f"{mode}:{trial}:{c['id']}"
    cfg={"lmcache.lab.id":key,"lmcache.lab.mode":mode}
    body=dict(model="bench",prompt=c["ids"],temperature=0,ignore_eos=True,max_tokens=1,
              logprobs=10,return_token_ids=True,return_tokens_as_token_ids=True,stream=False)
    if mode in ("read","decline"):
        body["kv_transfer_params"]=cfg
    elif mode=="fresh":
        body["cache_salt"]=sha256(key.encode()).hexdigest()
    elif mode!="local":
        raise ValueError(mode)
    start=time.time()
    async with s.post(url+"/v1/completions",json=body) as resp:
        result=await resp.json()
        if resp.status!=200:
            raise RuntimeError(str(result)[:400])
    out=result["choices"][0]
    assert result["usage"]["prompt_tokens"]==len(c["ids"])
    assert result["usage"]["completion_tokens"]==len(out["token_ids"])==1
    logits=out["logprobs"]["top_logprobs"][0]
    scores={int(k.split(":")[-1]):v for k,v in logits.items()}
    token=out["token_ids"][0]
    assert len(scores)>=2 and scores[token]>=max(scores.values())-1e-5
    return dict(key=key,start=start,end=time.time(),mode=mode,token=token,top=scores)


async def run(url,root,origin):
    import aiohttp
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as s:
        await complete(s,url,dict(id="warm",token_ids=[81]*95,max_tokens=8),time.perf_counter())
        await asyncio.sleep(.6)
        for n in LENGTHS:
            await burst(s,url,root,"hit","read",-1,n,8,"prime")
            await asyncio.sleep(.6)
        for i,c in enumerate(cases(origin)):
            order=("read","decline","decline","read")
            if i%2:
                order=("decline","read","read","decline")
            before=await metrics(s,url)
            rows=[await one(s,url,c,mode,j) for j,mode in enumerate(order)]
            delta=await sources(s,url,before,len(c["ids"])*4)
            assert delta==dict(local_cache_hit=0,external_kv_transfer=2*c["n"],
                               local_compute=4*len(c["ids"])-2*c["n"]),delta
            with (root/"replay.jsonl").open("a") as f:
                record={k:v for k,v in c.items() if k!="ids"}
                print(json.dumps(dict(**record,source=delta,rows=rows,
                      digest=sha256(json.dumps(c["ids"]).encode()).hexdigest())),file=f)
            if i%5==0:
                print(i+1,c["id"],[r["token"] for r in rows],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("origin",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"plan.json",dict(**metadata(args.model),study="first_difference",
         source_sha256=sha256(args.origin.read_bytes()).hexdigest(),samples=98,repeat=2))
    with start(args.out/"0-replay-mp.log","default",host_gb=10) as config:
        config.update(kv_connector="AfterHitConnector",kv_connector_module_path="after_hit")
        port=free_port()
        cmd=vllm_args(args.model,port,1024,4096,8,False)
        cmd.extend(["--kv-transfer-config",json.dumps(config)])
        with service(cmd,port,args.out/"0-replay-engine.log") as url:
            asyncio.run(run(url,args.out,args.origin))
