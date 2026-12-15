"""Compare two copies of the same prefix produced by a single priming run."""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

from gpu_pairs import metrics
from load_study import LENGTHS, burst
from replay_first import cases, one, sources
from runtime import complete, free_port, metadata, save, service, vllm_args
from server import start


async def clear_local(s,url):
    # One request at a time. No in-flight requests are cancelled by this reset.
    for trial in range(30):
        async with s.post(url+"/reset_prefix_cache?reset_external=false&reset_running_requests=false") as r:
            r.raise_for_status()
            if (await r.json())["success"]:
                return trial+1
        await asyncio.sleep(.1)
    raise RuntimeError("GPU prefix cache still in use")


async def run(url,root,origin,path):
    import aiohttp
    async with aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(path)),
                                     timeout=aiohttp.ClientTimeout(total=180)) as s:
        await complete(s,url,dict(id="warm",token_ids=[81]*95,max_tokens=8),time.perf_counter())
        await asyncio.sleep(.6)
        for n in LENGTHS:
            await burst(s,url,root,"hit","read",-1,n,8,"prime")
            await asyncio.sleep(.6)
        probes=cases(origin)
        for mode in ("local","read","decline"):
            for i,c in enumerate(probes):
                attempts=0 if mode=="local" else await clear_local(s,url)
                before=await metrics(s,url)
                row=await one(s,url,c,mode,0)
                n=c["n"]
                delta=await sources(s,url,before,len(c["ids"]))
                with (root/"paired.jsonl").open("a") as f:
                    entry=dict(id=c["id"],row=row,source=delta,reset_attempts=attempts,
                               digest=sha256(json.dumps(c["ids"]).encode()).hexdigest())
                    print(json.dumps(entry),file=f)
                expect=dict(local_cache_hit=n if mode=="local" else 0,
                    external_kv_transfer=n if mode=="read" else 0,
                    local_compute=len(c["ids"])-(0 if mode=="decline" else n))
                if delta!=expect:
                    raise ValueError(f"{mode}: expected {expect}, got {delta}")
                if i%10==0:
                    print(mode,i+1,c["id"],row["token"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("origin",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"plan.json",dict(**metadata(args.model),study="paired_origin",
         source_sha256=sha256(args.origin.read_bytes()).hexdigest(),samples=98))
    with start(args.out/"0-paired-mp.log","default",host_gb=10) as config:
        config.update(kv_connector="AfterHitConnector",kv_connector_module_path="after_hit")
        port=free_port()
        cmd=vllm_args(args.model,port,1024,4096,8,True)
        cmd.extend(["--kv-transfer-config",json.dumps(config)])
        with tempfile.TemporaryDirectory() as directory:
            sock=Path(directory)/"bench.sock"
            with service(cmd,port,args.out/"0-paired-engine.log",private_socket=sock) as url:
                asyncio.run(run(url,args.out,args.origin,sock))
