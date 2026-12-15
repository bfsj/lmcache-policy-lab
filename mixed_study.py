"""Holdout: does the prechosen 1024-token cutoff help a mixed burst?"""
import argparse
import asyncio
import hashlib
from itertools import permutations
import json
from pathlib import Path
import time

from gpu_pairs import metrics
from load_study import LENGTHS, tokens
from runtime import complete, free_port, metadata, save, service, vllm_args
from server import start

ARMS = ("read", "decline", "threshold")
ORDERS = tuple(permutations(ARMS))


def examples(rep):
    for lane in range(8):
        size = LENGTHS[(lane + max(rep,0)) % len(LENGTHS)]
        anchor = tokens(f"holdout/{size}/{lane//4}", size)
        suffix = tokens(f"suffix/{rep}/{lane}",17 if rep<0 else 257)
        yield size, dict(id=f"mix/{rep}/{lane}",token_ids=anchor+suffix,max_tokens=4 if rep<0 else 64)


async def measure(session,url,root,rep,arm):
    pairs = list(examples(rep))
    required = sum(size for size,_ in pairs if rep!=-1 and
                   (arm=="read" or (arm=="threshold" and size>=1024)))
    before = await metrics(session,url)
    start_time = time.perf_counter()+.025
    async def send(req):
        cfg = {"lmcache.lab.id":arm+":"+req["id"], "lmcache.lab.mode":arm}
        record = await complete(session,url,req,start_time,{"kv_transfer_params":cfg})
        record["prep_ms"] = 0
        record["input_sha256"] = hashlib.sha256(json.dumps(req["token_ids"]).encode()).hexdigest()
        return record
    rows = await asyncio.gather(*(send(req) for _,req in pairs))
    total = sum(len(req["token_ids"]) for _,req in pairs)
    for _ in range(100):
        after = await metrics(session,url)
        diff = {k:after[k]-before[k] for k in after}
        if sum(diff.values()) >= total:
            break
        await asyncio.sleep(.05)
    record = dict(study="mixed",kind="prime" if rep==-1 else "warm" if rep<0 else "measure",
                  arm=arm,rep=rep,size=0,width=8,before=before,after=after,observed=diff,rows=rows)
    with (root/"bursts.jsonl").open("a") as f:
        print(json.dumps(record,separators=(",",":")),file=f)
    print(rep,arm,diff,flush=True)
    if diff != dict(local_cache_hit=0,local_compute=total-required,external_kv_transfer=required):
        raise ValueError("Unexpected source ledger")
    await asyncio.sleep(1 if rep<0 else .10)


async def exercise(url,root):
    import aiohttp
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as s:
        await complete(s,url,dict(id="warm",token_ids=[81]*95,max_tokens=8),time.perf_counter())
        await asyncio.sleep(.6)
        await measure(s,url,root,-1,"read")
        for a in ARMS:
            await measure(s,url,root,-2,a)
        for rep,order in enumerate(ORDERS):
            for a in order:
                await measure(s,url,root,rep,a)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    root=args.out
    root.mkdir(parents=True,exist_ok=False)
    save(root/"plan.json",dict(**metadata(args.model),study="mixed",rounds=6,
                                orders=ORDERS,concurrency=8,outputs=64,host_gb=10,budget=1024))
    with start(root/"0-mixed-mp.log","default",host_gb=10) as config:
        config.update(kv_connector="AfterHitConnector",kv_connector_module_path="after_hit")
        port=free_port()
        cmd=vllm_args(args.model,port,1024,4096,8,False)
        cmd.extend(["--kv-transfer-config",json.dumps(config)])
        with service(cmd,port,root/"0-mixed-engine.log") as url:
            asyncio.run(exercise(url,root))
