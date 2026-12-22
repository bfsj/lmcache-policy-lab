"""Bounded, online prefix admission for a single writer; observe even denied keys."""
from collections import OrderedDict
from joint_policy import Admission,Sketch


class WindowGate:
    def __init__(self,minimum=2,capacity=4096,depth=1<<30):
        self.counts=OrderedDict()
        self.capacity=capacity
        self.minimum=minimum
        self.depth=depth

    def limit(self,keys):
        n=0
        for i,k in enumerate(keys[:self.depth]):
            count=min(self.minimum,self.counts.get(k,0)+1)
            self.counts[k]=count
            self.counts.move_to_end(k)
            if len(self.counts)>self.capacity:
                self.counts.popitem(last=False)
            if i==n and count>=self.minimum:
                n+=1
        return n


class ReadOwners:
    """Scheduler-local deduplication hints. Only APC can confirm a local hit."""
    def __init__(self):
        self.owners={}

    def decide(self,key,uid,remaining,minimum,elapsed):
        if key is None or remaining<minimum:
            return "independent"
        if self.owners.setdefault(key,uid)==uid:
            return "owner"
        return "wait" if elapsed<.5 else "fallback"

    def release(self,key,uid):
        if self.owners.get(key)==uid:
            self.owners.pop(key)


class Gate:
    def __init__(self,writer):
        self.writer=writer
        if writer in ("all","freq"):
            self.inner=Admission(writer)
        elif writer.startswith("lru"):
            _,threshold,capacity=writer.split("_")
            self.inner=WindowGate(int(threshold),int(capacity))
        elif writer.startswith("cap"):
            self.depth=int(writer[3:])
        elif writer.startswith("sketch"):
            self.sketch=Sketch()
            self.threshold=int(writer[6:])
        else:
            raise ValueError(writer)

    def limit(self,keys):
        if self.writer.startswith("cap"):
            return min(len(keys),self.depth)
        if self.writer.startswith("sketch"):
            n=0
            for i,k in enumerate(keys):
                if self.sketch.observe(k)>=self.threshold and i==n:
                    n+=1
            return n
        return self.inner.limit(keys)
