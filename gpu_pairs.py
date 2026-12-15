"""GPU follow-up, serialized requests. Compare attribution before using timings."""
import argparse
import asyncio
import json
from pathlib import Path
import re
import time

from policy import hints
from runtime import complete, free_port, metadata, save, service, vllm_args
from server import start

SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")
ARMS = ("default","recompute","residual")


def parse_sources(text):
    totals = dict.fromkeys(SOURCES,0)
    for line in text.splitlines():
        if not line.startswith("vllm:prompt_tokens_by_source_total{"):
            continue
        match = re.search(r'source="([^"]+)"',line)
        if match and match[1] in totals:
            totals[match[1]] += int(float(line.rsplit("}",1)[1].strip().split()[0]))
    return totals


async def metrics(session,url):
    async with session.get(url+"/metrics") as response:
        response.raise_for_status()
        return parse_sources(await response.text())


def examples(size, trial, local):
    # Every trial has independent keys. Suffixes are shorter than one LMCache chunk.
    x = 1000+trial*100+size*4
    common = [x]*512
    branch = [x+1]*(512*size)
    if local:
        yield "prime",common+[31]*17
        yield "branch",common+branch+[32]*17
    else:
        yield "prime",branch+[31]*17
        yield "repeat",branch+[32]*17


async def measure(url,arm,trial,local,out):
    import aiohttp
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        await complete(session,url,dict(id="warm",token_ids=[81]*95,max_tokens=8),time.perf_counter())
        await asyncio.sleep(.5)
        rows = []
        for size in (1,2,4):
            for kind, ids in examples(size,trial,local):
                before = await metrics(session,url)
                t = time.perf_counter()
                params = hints(ids,512) if arm=="residual" else {}
                if arm=="recompute":
                    params["lmcache.skip_load"] = True
                added = (time.perf_counter()-t)*1000
                req = dict(id=f"{trial}-{kind}-{size}", token_ids=ids,max_tokens=8)
                row = await complete(session,url,req,time.perf_counter(),{"kv_transfer_params":params})
                for _ in range(60):
                    after = await metrics(session,url)
                    diff = {k:after[k]-before[k] for k in SOURCES}
                    if sum(diff.values()) == len(ids):
                        break
                    await asyncio.sleep(.1)
                if sum(diff.values()) != len(ids) or min(diff.values()) < 0:
                    raise ValueError(f"Cannot attribute token sources, {before=}, {after=}")
                row.update(sources=diff,kind=kind,chunks=size,client_prep_ms=added,
                           ttft_ms=added+row["events"][0][0])
                rows.append(row)
                save(out,rows)
                await asyncio.sleep(.5)


def audit(root, trial, local):
    arms = {a:json.loads((root/f"{trial}-{a}.json").read_bytes()) for a in ARMS}
    if not all(len(rows)==6 for rows in arms.values()):
        raise ValueError("incomplete trial")
    comparisons = []
    for i in range(6):
        rows = [arms[a][i] for a in ARMS]
        if len({r["id"] for r in rows})!=1:
            raise ValueError("different request orders")
        verified = True
        for arm,r in zip(ARMS,rows):
            external = r["chunks"]*512 if r["kind"]=="repeat" and arm!="recompute" else 0
            gpu = 512 if local and r["kind"]=="branch" else 0
            expected = dict(external_kv_transfer=external,local_cache_hit=gpu,
                            local_compute=r["input_tokens"]-external-gpu)
            verified &= r["sources"] == expected
        outputs = [tuple(t for _,ids in r["events"] for t in ids) for r in rows]
        comparisons.append(dict(id=rows[0]["id"], attribution_verified=verified,
                                outputs_equal=len(set(outputs))==1,
                                ttft_ms={a:r["ttft_ms"] for a,r in zip(ARMS,rows)}))
    save(root/f"audit-{trial}.json",comparisons)
    if not all(r["attribution_verified"] for r in comparisons):
        raise ValueError("Observed token sources differ from expected sources. Inspect raw records.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--local",action="store_true",help="Enable vLLM APC and branch after a 512-token common prompt")
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"plan.json",dict(**metadata(args.model),local=args.local,smoke=args.smoke))
    for trial in range(1 if args.smoke else 3):
        for arm in ARMS[trial:]+ARMS[:trial]:
            label = f"{trial}-{arm}"
            with start(args.out/(label+"-mp.log"),arm) as connector:
                port = free_port()
                cmd = vllm_args(args.model,port,1024,4096,8,args.local)
                cmd.extend(["--kv-transfer-config",json.dumps(connector)])
                with service(cmd,port,args.out/(label+"-engine.log")) as url:
                    asyncio.run(measure(url,arm,trial,args.local,args.out/(label+".json")))
        audit(args.out,trial,args.local)


if __name__=="__main__":
    main()
