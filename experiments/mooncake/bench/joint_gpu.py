"""Balanced four-arm Mooncake HTTP replay. Only run under gpu_guard."""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from gpu_pairs import metrics
from joint_policy import ARMS
from tools import profiles, prompt
from tools import HERE, dataset
from tools import sources
from runtime import complete, free_port, save, service, vllm_args
from server import start
from tools import settings, send


async def benchmark(url,root,blocks,*,sequence=None,setup=None):
    import aiohttp
    # No pooled HTTP sockets. A long burst can outlive the server's keepalive.
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900),
                                     connector=aiohttp.TCPConnector(limit=0,force_close=True)) as s:
        prime = dict(id="warm",token_ids=[81]*1024+[8],max_tokens=8)
        await complete(s,url,prime,time.perf_counter(),dict(cache_salt="warm-joint-nonshared"))
        await asyncio.sleep(1)
        await study(s,url,root,blocks,sequence,setup)


def schedule(probe=False):
    if probe:
        for arm in ARMS:
            yield "returning",1,arm
        return
    # Williams square. Each arm in each position once, every predecessor once.
    for i in range(4):
        for name in (("conversation","toolagent") if i%2==0 else ("toolagent","conversation")):
            for j in (0,1,3,2):
                yield name,i+1,ARMS[(i+j)%4]


def returning(data,cap):
    # Mechanism probe picked after scanning for repeated conversation prefixes.
    # Preserve chronological order, timestamps and input lengths. Retain
    # requests with >=2 outputs fitting the same model context.
    meta=json.loads((HERE/"traces.json").read_bytes())["conversation"]
    records=dataset(data,"conversation",meta,False)
    ids=[i for i in range(10268,10351) if records[i]["output_length"]>=2 and
         records[i]["input_length"]+cap<=24576]
    times=[10268,10292,10305,10324,10350]
    assert set(times)<=set(ids)
    assert len({tuple(records[i]["hash_ids"][:4]) for i in times})==1
    return ids,times,records


def windows(data, cap, probe=False):
    if probe:
        indices,targets,records=returning(data,cap)
        tasks=[]
        for i in indices:
            req=prompt("conversation",i,records[i])
            req["max_tokens"]=min(req["max_tokens"],cap)
            tasks.append((req,records[i]["timestamp"]-records[indices[0]]["timestamp"]))
        return {"returning":(dict(indices=indices,targets=targets),tasks)}
    out = {}
    for name,info,records in profiles(data):
        tasks = []
        for i,r in enumerate(records,info["begin"]):
            req = prompt(name,i,r)
            req["max_tokens"] = min(req["max_tokens"],cap)
            tasks.append((req,r["timestamp"]-records[0]["timestamp"]))
        out[name] = info,tasks
    return out


def ledger(log, start, stop):
    with log.open("rb") as f:
        f.seek(start)
        segment = f.read(stop-start).decode(errors="replace")
    stores = [(int(x),int(y)) for x,y in re.findall(r"Stored (\d+) of (\d+) requested tokens",segment)]
    retrieved = [int(x) for x in re.findall(r"Retrieved (\d+) tokens",segment)]
    return dict(stored=sum(x for x,_ in stores), offered=sum(y for _,y in stores),
                retrieved=sum(retrieved), n_store=len(stores), n_read=len(retrieved),
                warning=segment.count(" WARNING:"), error=segment.count(" ERROR:"))


async def study(s,url,root,blocks,sequence=None,setup=None):
    log = root/"mp.log"
    cmd = json.loads(log.read_bytes().splitlines()[0])
    port = cmd[cmd.index("--http-port")+1]
    for name,rep,mode in (schedule("returning" in blocks) if sequence is None else sequence):
        samples = root.with_suffix(".jsonl").read_bytes().splitlines()
        if any(x["external"] for x in map(json.loads,samples[:-1]) if x["phase"]=="run"):
            raise RuntimeError("Unclassified GPU process, stopping before next window")
        label = f"{name}-{rep}-{mode}"
        salt = sha256(("joint-v1/"+label).encode()).hexdigest()
        reqs = blocks[name][1]
        async with s.post(f"http://127.0.0.1:{port}/cache/clear",
                          json={"tier":"l1","force":False}) as res:
            clear = await res.json()
            if res.status!=200 or clear.get("status")!="ok":
                raise ValueError(clear)
        if setup:
            await setup(s,url,root,name,mode,label,salt)
        before = await metrics(s,url)
        total = sum(len(r["token_ids"]) for r,_ in reqs)
        start = log.stat().st_size
        t0 = time.perf_counter()+.2
        print("begin",label,len(reqs),time.time(),flush=True)
        async def one(req,delay):
            key = label+":"+req["id"]
            row = await send(s,url,req,t0+delay/1000,key,mode,salt)
            row.update(offset_ms=delay,key=key)
            with (root/(label+".jsonl")).open("a") as f:
                print(json.dumps(row,separators=(",",":")),file=f)
        await asyncio.gather(*(one(*task) for task in reqs))
        delta = await sources(s,url,before,total)
        if sum(delta.values())!=total:
            raise ValueError(delta)
        await asyncio.sleep(.8)
        stop = log.stat().st_size
        stats = ledger(log,start,stop)
        event = dict(label=label,trace=name,rep=rep,mode=mode,observed=delta,
                     salt=salt,clear=clear,mp_range=[start,stop],mp=stats)
        with (root/"windows.jsonl").open("a") as f:
            print(json.dumps(event),file=f)
        print("end",label,delta,stats,flush=True)
        if stats["error"]:
            raise ValueError("MP errors")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--cap",type=int,default=16)
    p.add_argument("--repeat-probe",action="store_true")
    a=p.parse_args()
    root=a.out
    root.mkdir(parents=True,exist_ok=False)
    blocks=windows(a.data,a.cap,a.repeat_probe)
    save(root/"plan.json",dict(**settings(a.model),study="joint",apc=True,
        traces=json.loads((HERE/"traces.json").read_bytes()),cap=a.cap,arrival_scale=1,
        windows={k:v[0] for k,v in blocks.items()},schedule=list(schedule(a.repeat_probe))))
    with start(root/"mp.log","default",host_gb=10) as config:
        config.update(kv_connector="JointConnector",kv_connector_module_path="joint_connector")
        config["kv_connector_extra_config"]["lmcache.mp.eager_prefetch"]=False
        port=free_port()
        cmd=vllm_args(a.model,port,1024,24576,4,True)
        cmd.extend(["--kv-transfer-config",json.dumps(config)])
        with service(cmd,port,root/"engine.log") as url:
            asyncio.run(benchmark(url,root,blocks))
