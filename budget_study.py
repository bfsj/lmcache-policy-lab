"""Vary the short-hit ratio at fixed suffix, generation length and budget."""
import argparse
import asyncio
import hashlib
from itertools import permutations
import json
from pathlib import Path
import random
import time

from gpu_pairs import metrics
from load_study import tokens
from replay_first import sources
from runtime import complete, free_port, metadata, save, service, vllm_args
from server import start

SHAPES=((1,1),(4,4),(8,8),(8,2),(8,6))
ORDERS=tuple(permutations(("read","threshold","budget")))


def shape_order(rep):
    order=list(SHAPES)
    random.Random(f"layout-{rep}").shuffle(order)
    return order


def inputs(rep,width,short,tail=257):
    for lane in range(width):
        size=512 if (lane+max(0,rep))%width<short else 2048
        key=f"work/{rep}/{width}/{short}/{lane}"
        data=tokens(f"shift/{lane}/{size}",size)+tokens("tail/"+key,tail)
        yield size, dict(id=key,token_ids=data,max_tokens=4 if rep<0 else 32)


async def measure(session,url,root,rep,width,short,arm,tail):
    pairs=list(inputs(rep,width,short,tail))
    before=await metrics(session,url)
    begin=time.perf_counter()+.025
    async def send(req):
        cfg={"lmcache.lab.id":arm+":"+req["id"],"lmcache.lab.mode":arm}
        x=await complete(session,url,req,begin,{"kv_transfer_params":cfg})
        x["prep_ms"]=0
        x["input_sha256"]=hashlib.sha256(json.dumps(req["token_ids"]).encode()).hexdigest()
        return x
    rows=await asyncio.gather(*(send(r) for _,r in pairs))
    total=sum(len(r["token_ids"]) for _,r in pairs)
    delta=await sources(session,url,before,total)
    entry=dict(rep=rep,width=width,short=short,arm=arm,rows=rows,observed=delta)
    with (root/"bursts.jsonl").open("a") as f:
        print(json.dumps(entry,separators=(",",":")),file=f)
    print(rep,width,short,arm,delta,flush=True)
    top=sum(n for n,_ in pairs) if rep!=-1 else 0
    lower=sum(n for n,_ in pairs if n>512) if rep!=-1 else 0
    ext=delta["external_kv_transfer"]
    if not (lower<=ext<=top and (arm!="read" or ext==top) and
            (arm!="threshold" or ext==lower) and delta["local_cache_hit"]==0
            and delta["local_compute"]==total-ext):
        raise RuntimeError("Unexpected prompt sources")
    await asyncio.sleep(1 if rep<0 else .10)


async def run(url,root,tail):
    import aiohttp
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as s:
        await complete(s,url,dict(id="warm",token_ids=[81]*95,max_tokens=8),time.perf_counter())
        await asyncio.sleep(.6)
        for short in (0,8):
            await measure(s,url,root,-1,8,short,"read",tail)
        for arm in ORDERS[0]:
            await measure(s,url,root,-2,8,4,arm,tail)
        for rep in range(6):
            for w,short in shape_order(rep):
                for arm in ORDERS[(rep+SHAPES.index((w,short)))%6]:
                    await measure(s,url,root,rep,w,short,arm,tail)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--tail",type=int,choices=(17,257),default=257)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"plan.json",dict(**metadata(args.model),study="load_budget",orders=ORDERS,
         shapes=SHAPES,tail=args.tail,outputs=32,budget=1024,host_gb=10))
    with start(args.out/"0-budget-mp.log","default",host_gb=10) as config:
        config.update(kv_connector="BudgetConnector",kv_connector_module_path="budget_connector")
        port=free_port()
        cmd=vllm_args(args.model,port,1024,4096,8,False)
        cmd.extend(["--kv-transfer-config",json.dumps(config)])
        with service(cmd,port,args.out/"0-budget-engine.log") as url:
            asyncio.run(run(url,args.out,args.tail))
