"""Step-wide input quota for text-only, non-speculative vLLM (max 4 requests)."""
from typing import NamedTuple
import hashlib

ARMS=('native','default','previous','aggregate')
ORDER=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
# The native arm has no per-request threshold. The historical default uses 512.
LATE=16384
class Rule(NamedTuple):
    per_request:int
    input_ceiling:int
    step_limit:int
def allocation(arm,n_decode,n_prefill,progress):
    """Use only current scheduler state, never future lengths or batch labels."""
    if arm not in ARMS and arm!='warm':raise ValueError(arm)
    if min(n_decode,n_prefill)<0:raise ValueError('negative count')
    if arm in ('warm','native'):return Rule(0,1024,1024)
    late=n_decode>0 and progress>=LATE
    individual=384 if late and arm!='default' else 512
    if arm!='aggregate' or not n_decode or not n_prefill:
        return Rule(individual,1024,1024)
    # Keep FCFS order. Reserve one decode slot per active stream, and split the
    # prefill budget even when an older prefill precedes decoder(s) in running.
    slots=min(max(0,4-n_decode),n_prefill)
    if not slots:return Rule(individual,1024,1024)
    share=individual//(16*slots)*16
    return Rule(share,individual,individual+n_decode)
def identify(rep,arm):
    if rep not in range(1,9) or arm not in ('default','quota'):raise ValueError((rep,arm))
    return {('default',False):'native',('default',True):'default',
            ('quota',False):'previous',('quota',True):'aggregate'}[(arm,rep>4)]
def runs(names,rounds):
    assert (names,rounds)==('AB',8)
    for i,order in enumerate(ORDER,1):
        for g in names:
            for a in order if g=='A' else reversed(order):
                yield g, i+(4 if a in (1,3) else 0), ('default' if a<2 else 'quota')
def mapping():
    result={hashlib.sha256(b'unmeasured/warm').hexdigest():('warm',False)}
    for g,i,arm in runs('AB',8):
        label=f'{g}-{i}-{arm}'
        result[hashlib.sha256(('slots-v1/'+label).encode()).hexdigest()]=(label,arm=='quota')
    return result
def tag(label):
    if label in ('warm',None):return 'warm'
    g,i,arm=label.split('-')
    return identify(int(i),arm)
