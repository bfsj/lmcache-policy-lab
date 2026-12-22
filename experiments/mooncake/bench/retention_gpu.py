"""Real vLLM/LMCache replay before and after a GPU-only prefix cache reset."""
import argparse
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

from gpu_pairs import metrics
from joint_gpu import ledger
from tools import prompt
from tools import HERE,dataset
from tools import clear_local
from tools import sources
from runtime import complete,free_port,save,service,vllm_args
from server import start
from tools import settings,send
from joint_policy import prompt_keys,CHUNK
from retention_policy import Gate

ARMS=("default","joint","window","promote")
FLIGHT=("base","index","long","all")
COMBO=("default","promote","merge2k","merge")


def schedule(flight=False,combo=False):
    arms=FLIGHT if flight else COMBO if combo else ARMS
    for i in range(4):
        for label in (("half","late") if i%2==0 else ("late","half")):
            for pos in (0,1,3,2):
                yield label,i+1,arms[(pos+i)%4]


def episodes(data):
    meta=json.loads((HERE/"traces.json").read_bytes())["toolagent"]
    r=dataset(data,"toolagent",meta,False)
    sets={}
    for label,fraction in (("half",.5),("late",.75)):
        start=r[int(len(r)*fraction)]["timestamp"]
        times=sorted({x["timestamp"] for x in r if x["timestamp"]>=start})[:3]
        groups={"before":[],"after":[]}
        for i,row in enumerate(r):
            if row["timestamp"] not in times or row["input_length"]>15000 or row["output_length"]<2:
                continue
            req=prompt("toolagent",i,row)
            req["max_tokens"]=min(req["max_tokens"],16)
            stage="before" if row["timestamp"]<times[2] else "after"
            groups[stage].append((req,row["timestamp"]-(start if stage=="before" else times[2])))
        sets[label]=groups
    return sets


def salt(name,rep,arm):
    return sha256(f"retention/restart/{name}/{rep}/{arm}".encode()).hexdigest()


def hot_prefixes(past):
    gate=Gate("lru_3_4096")
    seeds={}
    for r,_ in past:
        keys=list(prompt_keys(r["token_ids"]))
        n=gate.limit(keys)
        if n:
            seeds[tuple(keys[:n])]=r["token_ids"][:n*CHUNK]
    paths=[v for k,v in seeds.items() if not any(len(t)>len(k) and t[:len(k)]==k for t in seeds)]
    assert len(paths)==3 and sorted(len(v) for v in paths)==[512,2560,6144]
    return paths


async def fill(s,url,log,namespace,past):
    seeds=hot_prefixes(past)
    start=log.stat().st_size
    before=await metrics(s,url)
    prepared=[]
    for i,path in enumerate(seeds):
        item=dict(id=f"hot/{i}",token_ids=path+[31],max_tokens=2)
        r=await complete(s,url,item,time.perf_counter(),dict(cache_salt=namespace,
                        kv_transfer_params={"lmcache.lab.seed":True}))
        prepared.append(r)
    total=sum(len(x)+1 for x in seeds)
    stats=await sources(s,url,before,total)
    await asyncio.sleep(.5)
    io=ledger(log,start,log.stat().st_size)
    assert io["stored"]==total-len(seeds) and not io["error"] and stats["local_compute"]==total
    return dict(seeds=prepared,mp=io,observed=stats)


async def drive(root,url,uds,sets,flight=False,combo=False):
    import aiohttp
    log=root/"mp.log"
    command=json.loads(log.read_bytes().splitlines()[0])
    port=command[command.index("--http-port")+1]
    timeout=aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(uds),limit=0,force_close=True),timeout=timeout) as s, aiohttp.ClientSession(timeout=timeout) as http:
        await complete(s,url,dict(id="warm",token_ids=[81]*1024+[8],max_tokens=8),time.perf_counter())
        await asyncio.sleep(.8)
        for name,rep,arm in schedule(flight,combo):
            namespace=salt(name,rep,arm)
            for stage,group in sets[name].items():
                if flight and stage=="before":
                    continue
                mon=root.with_suffix(".jsonl").read_bytes().splitlines()
                if any(x["external"] for x in map(json.loads,mon[:-1]) if x["phase"]=="run"):
                    raise RuntimeError("Unclassified GPU activity")
                label=f"{name}-{rep}-{arm}-{stage}"
                reset=await clear_local(s,url)
                clear=None
                prepared=None
                if stage=="before" or flight:
                    async with http.post(f"http://127.0.0.1:{port}/cache/clear",json={"tier":"l1","force":False}) as res:
                        clear=await res.json()
                        assert res.status==200 and clear["status"]=="ok"
                if flight:
                    prepared=await fill(s,url,log,namespace,sets[name]["before"])
                    reset=await clear_local(s,url)
                before=await metrics(s,url)
                start=log.stat().st_size
                deadline=time.perf_counter()+.15
                async def request(req,offset):
                    key=label+":"+req["id"]
                    row=await send(s,url,req,deadline+offset/1000,key,arm,namespace)
                    row.update(key=key,offset_ms=offset)
                    return row
                rows=await asyncio.gather(*(request(*task) for task in group))
                total=sum(r["input_tokens"] for r in rows)
                observed=await sources(s,url,before,total)
                assert sum(observed.values())==total
                await asyncio.sleep(.75)
                end=log.stat().st_size
                io=ledger(log,start,end)
                record=dict(label=label,rep=rep,trace=name,mode=arm,stage=stage,salt=namespace,
                    reset=reset,clear=clear,rows=rows,observed=observed,mp_range=[start,end],mp=io)
                if flight:
                    record["warm"]=prepared
                with (root/"windows.jsonl").open("a") as f:
                    print(json.dumps(record,separators=(",",":")),file=f)
                print(label,observed,io["stored"],io["retrieved"],io["error"],flush=True)
                assert not io["error"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("data",type=Path)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--flight",action="store_true")
    modes.add_argument("--combo",action="store_true")
    a=p.parse_args()
    root=a.out
    root.mkdir(parents=True,exist_ok=False)
    sets=episodes(a.data)
    save(root/"plan.json",dict(**settings(a.model),study="flight" if a.flight else "combo" if a.combo else "retention",apc=True,cap=16,
        schedule=list(schedule(a.flight,a.combo)),traces=json.loads((HERE/"traces.json").read_bytes())))
    with start(root/"mp.log","default",host_gb=10) as cfg:
        cfg.update(kv_connector="RetentionConnector",kv_connector_module_path="retention_connector")
        if a.flight:
            cfg.update(kv_connector="FlightConnector",kv_connector_module_path="retention_flight")
        cfg["kv_connector_extra_config"]["lmcache.mp.eager_prefetch"]=False
        port=free_port()
        cmd=vllm_args(a.model,port,1024,24576,4,True)
        cmd.extend(["--kv-transfer-config",json.dumps(cfg)])
        with tempfile.TemporaryDirectory() as directory:
            sock=Path(directory)/"retention.sock"
            with service(cmd,port,root/"engine.log",private_socket=sock) as url:
                asyncio.run(drive(root,url,sock,sets,a.flight,a.combo))
