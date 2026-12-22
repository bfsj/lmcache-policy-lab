"""Paired vLLM + LMCache MP sessions. Test the public write-length setting, no other routing."""
import argparse
import asyncio
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time

from gpu_pairs import metrics
from runtime import complete,free_port,save,service,vllm_args
from server import start
from session_budget import BLOCK,Budget,MIB
from session_replay import WINDOWS,groups
from session_trace import load_ids,metadata


def runs(names,rounds):
    for i in range(rounds):
        for j,k in enumerate(names):
            arms=("default","quota") if (j%2==0)==(i%4 in (0,3)) else ("quota","default")
            for arm in arms:
                yield k,i+1,arm


def identify(label):
    return hashlib.sha256(label.encode()).hexdigest()


def deployment(index):
    """One isolated start of the per-round CPU configuration comparison."""
    if type(index) is not int or not 1<=index<=8:
        raise ValueError("expected a start index in 1..8")
    rep=(index+1)//2
    default=(index%2==1)==(rep in (1,4))
    arm="default" if default else "quota"
    return (1024 if default else 512),[[key,rep,arm] for key in "CD"]


def service_groups(records,name,crossover=False):
    stream=groups(records,WINDOWS[name],8 if crossover else 16,slots=8,width=2)
    if crossover:
        return [batch for batch in stream if batch[0]["cycle"]<2]
    return list(stream)


async def clear(s,url,mp,port):
    async with s.post(url+"/reset_prefix_cache?reset_external=false&reset_running_requests=false") as r:
        r.raise_for_status()
        assert (await r.json())["success"]
    async with mp.post(f"http://127.0.0.1:{port}/cache/clear",json={"tier":"l1","force":False}) as r:
        r.raise_for_status()
        res=await r.json()
        assert res["status"]=="ok"
    return res


async def count(s,url,before,total):
    for _ in range(160):
        now=await metrics(s,url)
        delta={k:v-before[k] for k,v in now.items()}
        if sum(delta.values())>=total:
            assert sum(delta.values())==total
            return delta
        await asyncio.sleep(.05)
    raise RuntimeError("missing input metrics")


def check(root,cpu,offset=0):
    if cpu:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==""
        return 0
    with root.with_suffix(".jsonl").open("rb") as src:
        src.seek(offset)
        for line in src:
            if not line.endswith(b"\n"):
                break
            x=json.loads(line)
            if x["phase"]=="run" and x["external"]:
                raise RuntimeError("External device activity")
            offset+=len(line)
    return offset


async def drive(a,plan,url,uds):
    import aiohttp
    root=a.out
    log=root/"mp.log"
    cmd=json.loads(log.read_bytes().splitlines()[0])
    port=cmd[cmd.index("--http-port")+1]
    budget=Budget(host_bytes=plan["host_bytes"],block_bytes=plan["block_bytes"])
    sessions=metadata(a.data/"corpus.json.gz")
    spec={}
    material={}
    for name in a.windows:
        batches=service_groups(sessions,name,"crossover" in plan or plan.get("single_active",False)
                               or plan.get("short_concurrent",False))
        for g in batches:
            for r in g:
                sid=r["sid"]
                if sid not in material:
                    material[sid]=load_ids(a.data,sessions[sid])
        spec[name]=batches
    timeout=aiohttp.ClientTimeout(total=900)
    async with aiohttp.ClientSession(connector=aiohttp.UnixConnector(path=str(uds),limit=0,force_close=True),timeout=timeout) as s,aiohttp.ClientSession(timeout=timeout) as mp:
        offset=check(root,a.cpu)
        seed=identify("unmeasured/warm")
        await complete(s,url,dict(id="warm",token_ids=[91]*1024+[31],max_tokens=4),time.perf_counter(),dict(cache_salt=seed))
        await asyncio.sleep(.85)
        if a.smoke:
            await smoke(a,s,url,mp,port,budget)
            return
        for name,rep,arm in plan["runs"]:
            offset=check(root,a.cpu,offset)
            label=f"{name}-{rep}-{arm}"
            namespace=identify("slots-v1/"+label)
            clear_result=await clear(s,url,mp,port)
            before=await metrics(s,url)
            start=log.stat().st_size
            rows=[]
            print("begin",label,time.time(),flush=True)
            for i,g in enumerate(spec[name]):
                offset=check(root,a.cpu,offset)
                deadline=time.perf_counter()
                async def issue(r):
                    # The configured count comes from the application, never from the measured trace's future.
                    params=budget.params(8) if arm=="quota" else {}
                    key=r["uid"]
                    req=dict(id=key,token_ids=material[r["sid"]][:r["n"]],max_tokens=16)
                    extra=dict(cache_salt=namespace)
                    if params:
                        extra["kv_transfer_params"]=params
                    out=await complete(s,url,req,deadline,extra)
                    out.update(monotonic_start=deadline+out["lag_ms"]/1000,
                               batch=i,cycle=r["cycle"],slot=r["slot"],turn=r["turn"],params=params,
                               input_hash=identify(json.dumps(req["token_ids"])),prep_ms=0)
                    return out
                batch=await asyncio.gather(*(issue(r) for r in g))
                rows.extend(batch)
                with (root/"batches.jsonl").open("a") as f:
                    print(json.dumps(dict(label=label,rows=batch),separators=(",",":")),file=f)
                print("batch",label,i,len(batch),round(max(x["e2e_ms"] for x in batch),2),flush=True)
            obs=await count(s,url,before,sum(r["input_tokens"] for r in rows))
            await asyncio.sleep(1.2)
            end=log.stat().st_size
            record=dict(label=label,name=name,rep=rep,arm=arm,namespace=namespace,
                        clear=clear_result,observed=obs,mp_range=[start,end],requests=len(rows),
                        start=min(r["start"] for r in rows),end=max(r["end"] for r in rows))
            with (root/"windows.jsonl").open("a") as f:
                print(json.dumps(record,separators=(",",":")),file=f)
            print("finish",label,obs,round(record["end"]-record["start"],3),flush=True)


async def smoke(a,s,url,mp,port,budget):
    for arm in ("default","quota"):
        label="pilot/"+arm
        await clear(s,url,mp,port)
        params=budget.params(8) if arm=="quota" else {}
        extra=dict(cache_salt=identify(label))
        if params:
            extra["kv_transfer_params"]=params
        n=max(15,budget.tokens(8)//BLOCK+2)*BLOCK
        req=dict(id=label,token_ids=[43,14,12,57]*(n//4)+[99],max_tokens=4)
        rows=[]
        for j in range(2):
            if j:
                async with s.post(url+"/reset_prefix_cache?reset_external=false&reset_running_requests=false") as r:
                    r.raise_for_status()
                    assert (await r.json())["success"]
            before=await metrics(s,url)
            row=await complete(s,url,req,time.perf_counter(),extra)
            row["obs"]=await count(s,url,before,len(req["token_ids"]))
            rows.append(row)
            print(label,j,round(row["e2e_ms"],3),row["obs"],flush=True)
            await asyncio.sleep(1.1)
        save(a.out/(arm+".json"),rows)
        assert rows[0]["obs"]["local_compute"]==n+1
        assert rows[1]["obs"]["local_cache_hit"]==0
        assert rows[1]["obs"]["external_kv_transfer"]==(budget.tokens(8) if params else n)


def main():
    p=argparse.ArgumentParser()
    for k in ("model","out","data"):
        p.add_argument(k,type=Path)
    p.add_argument("--windows",default="AB")
    p.add_argument("--gib",type=int,choices=(4,8,10,16,24),
                   help="Capacity sweep only: single A or B GPU window, four paired rounds")
    p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--budget",type=int,choices=(1024,512),default=1024,
                   help="One shared per-step token budget for both policies in this run")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--crossover",type=int,choices=range(1,9),
                   help="CPU-only deployment comparison, selects the fixed configuration by start index")
    subset=p.add_mutually_exclusive_group()
    subset.add_argument("--single-active",action="store_true",
                        help="C/D, allow one active sequence while two callers submit together")
    subset.add_argument("--short-concurrent",action="store_true",
                        help="GPU control with the exact short C/D inputs, max-num-seqs=4")
    p.add_argument("--ready-timeout",type=int,default=420,choices=(420,900),
                   help="Wait for initial service readiness, outside the measurement window")
    a=p.parse_args()
    if a.gib is not None and (a.cpu or a.smoke or a.crossover or a.single_active or a.short_concurrent
                              or a.windows not in ("A","B") or a.rounds!=4 or a.budget!=1024):
        p.error("--gib requires --windows A or B, GPU, four rounds and a 1024-token step budget")
    if a.ready_timeout!=420 and a.cpu:
        p.error("extended startup time is only used for cold GPU weight loading")
    if a.short_concurrent and a.cpu:
        p.error("--short-concurrent is a GPU control")
    if a.single_active or a.short_concurrent:
        if a.crossover or a.smoke or a.rounds!=4 or a.windows!="AB" or a.budget!=1024:
            p.error("short controls fix C/D, four rounds and a 1024-token step budget")
        a.windows="CD"
    if a.crossover:
        if not a.cpu or a.smoke or a.rounds!=4 or a.windows!="AB" or a.budget!=1024:
            p.error("use --crossover with --cpu and no other options")
        a.windows="CD"
        a.budget,assigned=deployment(a.crossover)
    assert a.windows and all(k in WINDOWS for k in a.windows) and len(set(a.windows))==len(a.windows)
    assert a.rounds>0
    a.out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((a.model/"config.json").read_bytes())
    assert (cfg["model_type"],cfg["num_key_value_heads"],cfg["head_dim"])==("qwen3",8,128)
    assert cfg["num_hidden_layers"] in (28,36)
    block_bytes=BLOCK*2*2*cfg["num_hidden_layers"]*cfg["num_key_value_heads"]*cfg["head_dim"]
    assert block_bytes==(56 if cfg["num_hidden_layers"]==28 else 72)*MIB
    host_bytes=142*block_bytes if a.cpu else 10*1024*MIB
    if a.gib is not None:
        if cfg["num_hidden_layers"]!=36:
            p.error("--gib requires the 36-layer Qwen3-4B model")
        host_bytes=a.gib*1024*MIB
    plan=dict(model=a.model.name,cpu=a.cpu,smoke=a.smoke,windows=a.windows,rounds=a.rounds,
              gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),runs=list(runs(a.windows,a.rounds)),
              block_bytes=block_bytes,host_bytes=host_bytes,step_budget=a.budget,
              versions={k:version(k) for k in ("vllm","lmcache","torch","tokenizers")})
    if a.gib is not None:
        # Keep B's original order when launched independently on another device.
        plan["runs"]=[r for r in runs("AB",a.rounds) if r[0]==a.windows]
    if a.crossover:
        plan.update(crossover=a.crossover,runs=assigned)
    if a.single_active:
        plan.update(single_active=True)
    if a.short_concurrent:
        plan.update(short_concurrent=True)
    if a.ready_timeout!=420:
        plan.update(ready_timeout=a.ready_timeout)
    save(a.out/"plan.json",plan)
    print(plan,flush=True)
    with start(a.out/"mp.log","default",host_gb=host_bytes/(1024*MIB)) as conf:
        conf["kv_connector_extra_config"]["lmcache.mp.eager_prefetch"]=False
        port=free_port()
        check(a.out,a.cpu)
        cmd=vllm_args(a.model,port,a.budget,24576,1 if a.single_active else 4,True)
        if a.cpu:
            cmd.extend(["--kv-cache-memory-bytes",str(130*block_bytes)])
        cmd.extend(["--kv-transfer-config",json.dumps(conf)])
        with tempfile.TemporaryDirectory() as t:
            sock=Path(t)/"session.sock"
            with service(cmd,port,a.out/"engine.log",timeout=a.ready_timeout,private_socket=sock) as url:
                asyncio.run(drive(a,plan,url,sock))


if __name__=="__main__":
    main()
