"""Same teacher-forced probes, native vLLM only. No LMCache service."""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import time

from gpu_pairs import metrics
from load_study import LENGTHS, request
from replay_first import cases, one, sources
from runtime import complete, free_port, metadata, save, service, vllm_args


async def run(url,root,origin):
    import aiohttp
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as s:
        await complete(s,url,dict(id="warm",token_ids=[81]*95,max_tokens=8),time.perf_counter())
        await asyncio.sleep(.6)
        for n in LENGTHS:
            before=await metrics(s,url)
            start=time.perf_counter()+.025
            res=await asyncio.gather(*(complete(s,url,request("hit",-1,n,8,j,True),start) for j in range(8)))
            delta=await sources(s,url,before,8*(n+17))
            assert delta==dict(local_compute=8*(n+17),local_cache_hit=0,external_kv_transfer=0)
            with (root/"prime.jsonl").open("a") as f:
                print(json.dumps(dict(n=n,rows=res,source=delta)),file=f)
            await asyncio.sleep(.6)
        probes=cases(origin)
        for mode in ("local","fresh"):
            for i,c in enumerate(probes):
                before=await metrics(s,url)
                row=await one(s,url,c,mode,0)
                hit=c["n"] if mode=="local" else 0
                delta=await sources(s,url,before,len(c["ids"]))
                with (root/"native.jsonl").open("a") as f:
                    entry=dict(id=c["id"],row=row,source=delta,
                               digest=sha256(json.dumps(c["ids"]).encode()).hexdigest())
                    print(json.dumps(entry),file=f)
                if delta!=dict(local_cache_hit=hit,external_kv_transfer=0,
                               local_compute=len(c["ids"])-hit):
                    raise ValueError(f"Expected {hit} local tokens. Actual {delta}")
                if i%10==0:
                    print(mode,i+1,c["id"],row["token"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("origin",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"plan.json",dict(**metadata(args.model),study="native_control",
         source_sha256=sha256(args.origin.read_bytes()).hexdigest(),samples=98))
    port=free_port()
    cmd=vllm_args(args.model,port,1024,4096,8,True)
    with service(cmd,port,args.out/"0-native-engine.log") as url:
        asyncio.run(run(url,args.out,args.origin))
