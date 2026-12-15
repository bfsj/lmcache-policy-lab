"""Controlled bursts for the cost of querying, reading and recomputing KV."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import random
import time

from gpu_pairs import metrics
from policy import hints
from runtime import complete, free_port, metadata, save, service, vllm_args
from server import start

LENGTHS = (512,1024,2048,3072)
WIDTHS = (1,4,8)
ROUNDS = 6


def tokens(seed,n):
    return random.Random(seed).choices(range(500,45000),k=n)


def request(study, rep, size, width, lane, prime=False):
    # Same model tokens in the two arms. Only app metadata selects the action.
    anchor = tokens(f"anchor/{lane}",512) if study == "branch" else []
    key = f"{study}/{rep}/{size}/{width}/{lane}"
    if study == "branch":
        prefix = [] if prime else tokens("new/"+key,size)
    else:
        prefix = tokens(f"hot/{size}/{lane}",size)
    ids = anchor + prefix + tokens(("prime/" if prime else "tail/")+key,17)
    return dict(id=key,token_ids=ids,max_tokens=4 if prime else 32)


def design(study):
    lengths = LENGTHS if study=="hit" else LENGTHS[:3]
    for rep in range(ROUNDS):
        cells = [(s,c) for s in lengths for c in WIDTHS]
        random.Random(7100+rep).shuffle(cells)
        for s,c in cells:
            yield rep,s,c


def expected(study,kind,arm,size,width):
    local = 512 if study=="branch" and kind=="measure" else 0
    external = size if study=="hit" and kind!="prime" and arm=="read" else 0
    total = (512 if study=="branch" else 0) + (0 if study=="branch" and kind=="prime" else size) + 17
    return dict(local_compute=(total-local-external)*width, local_cache_hit=local*width,
                external_kv_transfer=external*width)


async def burst(session,url,root,study,arm,rep,size,width,kind="measure"):
    rows = [request(study,rep,size,width,j,prime=kind=="prime") for j in range(width)]
    before = await metrics(session,url)
    start_time = time.perf_counter() + .025
    async def send(req):
        await asyncio.sleep(max(0,start_time-time.perf_counter()))
        t = time.perf_counter()
        cfg = {}
        if study=="hit":
            cfg = {"lmcache.lab.id":arm+":"+req["id"], "lmcache.lab.mode":arm}
        elif arm=="gate":
            cfg = hints(req["token_ids"],512)
        prep = (time.perf_counter()-t)*1000
        row = await complete(session,url,req,start_time,{"kv_transfer_params":cfg})
        row["prep_ms"] = prep
        row["input_sha256"] = hashlib.sha256(json.dumps(req["token_ids"]).encode()).hexdigest()
        return row
    results = await asyncio.gather(*(send(req) for req in rows))
    required = expected(study,kind,arm,size,width)
    for _ in range(100):
        after = await metrics(session,url)
        diff = {k:after[k]-before[k] for k in after}
        if sum(diff.values())>=sum(required.values()):
            break
        await asyncio.sleep(.05)
    record = dict(study=study,kind=kind,arm=arm,rep=rep,size=size,width=width,
                  before=before,after=after,observed=diff,rows=results)
    with (root/"bursts.jsonl").open("a") as f:
        print(json.dumps(record,separators=(",",":")),file=f)
    print(kind,rep,size,width,arm,diff,flush=True)
    if diff!=required:
        raise ValueError(f"Token source mismatch {diff} vs {required}")
    await asyncio.sleep(.25 if kind=="prime" else .08)


async def exercise(url,root,study,arm,group,smoke):
    import aiohttp
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as session:
        await complete(session,url,dict(id="warm",token_ids=[81]*95,max_tokens=8),time.perf_counter())
        await asyncio.sleep(.6)
        if study=="hit":
            for s in LENGTHS:
                await burst(session,url,root,study,"read",-1,s,8,"prime")
                await asyncio.sleep(.6)
                for a in ("read","decline"):
                    await burst(session,url,root,study,a,-2,s,1,"warm")
            for rep,s,c in design(study):
                if smoke and (rep or s!=512):
                    continue
                arms = ("read","decline")
                if (rep+LENGTHS.index(s)+WIDTHS.index(c))%2:
                    arms = arms[::-1]
                for a in arms:
                    await burst(session,url,root,study,a,rep,s,c)
        else:
            await burst(session,url,root,study,arm,-group-1,0,8,"prime")
            await asyncio.sleep(.6)
            for rep,s,c in design(study):
                if rep//2 != group or (smoke and (rep or s!=512)):
                    continue
                await burst(session,url,root,study,arm,rep,s,c)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("study", choices=["hit","branch"])
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True,exist_ok=False)
    study = args.study
    save(root/"plan.json",dict(**metadata(args.model),study=study,smoke=args.smoke,rounds=ROUNDS,
                                lengths=LENGTHS if study=="hit" else LENGTHS[:3],
                                concurrency=WIDTHS,outputs=32,host_gb=10,budget=1024))
    groups = 1 if args.smoke or study=="hit" else 3
    for group in range(groups):
        arms = ["select"] if study=="hit" else ["default","gate"]
        for arm in (arms if group%2==0 else arms[::-1]):
            label=f"{group}-{arm}"
            with start(root/(label+"-mp.log"),"residual" if arm=="gate" else "default",host_gb=10) as config:
                if study=="hit":
                    config.update(kv_connector="AfterHitConnector",kv_connector_module_path="after_hit")
                port=free_port()
                cmd=vllm_args(args.model,port,1024,4096,8,study=="branch")
                cmd.extend(["--kv-transfer-config",json.dumps(config)])
                with service(cmd,port,root/(label+"-engine.log")) as url:
                    asyncio.run(exercise(url,root,study,arm,group,args.smoke))


if __name__=="__main__":
    main()
