"""Window assignment and closed-loop grouping from the benchmark."""
from hashlib import sha256
from session_budget import BLOCK
from session_trace import order

WINDOWS={"A":128,"B":144,"C":160,"D":176}


def groups(records,start,size,slots=8,width=2,jitter=False):
    if not 0<width<=slots:
        raise ValueError("bad admission width")
    serial=order(range(len(records)))[start:start+size]
    waiting=iter(i for i in serial if records[i]["ends"])
    active={}
    tick=0
    while True:
        for s in range(slots):
            if s not in active:
                uid=next(waiting,None)
                if uid is not None:
                    active[s]=(uid,0)
        if not active:
            break
        ids=sorted(active)
        if jitter:
            ids.sort(key=lambda s:sha256(f"round/{tick}/{start}/{s}".encode()).digest())
        for pos in range(0,len(ids),width):
            batch=[]
            for s in ids[pos:pos+width]:
                uid,j=active[s]
                r=records[uid]
                n=r["ends"][j]
                batch.append(dict(uid=f"agent/{uid}/{j}",sid=uid,turn=j,slot=s,cycle=tick,
                                  n=n,keys=[int(k,16) for k in r["keys"][:n//BLOCK]]))
                if j+1==len(r["ends"]):
                    del active[s]
                else:
                    active[s]=(uid,j+1)
            yield batch
        tick+=1
