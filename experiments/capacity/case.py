"""Reproduce the 10 GiB example, keeping prior step logs separate."""
from pathlib import Path
import gzip
import json
from collections import defaultdict
from statistics import median
from verify import measure, p95

BASE = Path(__file__).resolve().parent / 'evidence'


def replay(d, side):
    _, pairs, summary, _ = measure(d,'A',10)
    print("Current A10. Request times in ms. Medians over four rounds.")
    aggregate = defaultdict(list)
    target = {}
    for w,mp in zip(d['runs'], side['current_mp'],strict=True):
        assert w['label']==mp['label']
        name,rep,arm=w['label'].split('-')
        calls=w['calls']
        a,b=[c for c in calls if c['batch']==14]
        assert [a['id'],b['id']]==['agent/71/2','agent/60/1']
        assert a['start_ms']<=b['start_ms']
        target[arm] = [a,b]
        for c in (a,b):
            t=c['ms']
            assert len(t)==16
            aggregate[arm,c['id']].append((t[0],(t[-1]-t[0])/15,t[-1]))
        assert a['start_ms']+a['ms'][-1] < b['start_ms']+b['ms'][0]
        aggregate[arm,'batch'].append((b['start_ms']+b['e2e_ms']-a['start_ms'],))
        assert abs(mp['window_ms']-aggregate[arm,'batch'][-1][0])<2
        reads=[(t,n) for t,k,n in mp['mp'] if k=='Retrieved']
        assert all(0<t<mp['window_ms'] for t,_,_ in mp['mp'])
        if arm=='quota':
            assert [n for _,n in reads]==[6144,6144]
            assert max(t for t,_ in reads)<a['ms'][0]
        else:
            assert not reads
        rates={c['id']:(c['ms'][-1]-c['ms'][0])/15 for c in calls}
        order=sorted(rates,key=rates.get)
        assert rates[order[-2]]==p95(list(rates.values()))
        assert order[-2]==('agent/71/2' if arm=='quota' else 'agent/495/1')
        assert b['ms'][0]==p95([c['ms'][0] for c in calls])
        aggregate[arm,'P95'].append((b['ms'][0],rates[order[-2]]))
        aggregate[arm,'compute'].append((w['observed']['local_compute'],w['observed']['external_kv_transfer']))
    for key,rows in sorted(aggregate.items()):
        print(*key,[round(median(col),2) for col in zip(*rows)])
    print("P95 TPOT change per pair (%)", [round(r['tpot_pct'],2) for r in pairs])
    print('Median of four paired changes (%)',round(summary['tpot_median'],2))
    return target


def history(prior, target):
    print("Earlier instrumented A10, same two inputs, separate machine. No pooling.")
    print('round policy, step cap, mixed steps, first and last history before peer prefill, TPOT')
    assert len(prior)==len({q['label'] for q in prior})==16
    result=defaultdict(list)
    for q in sorted(prior,key=lambda r:r['label']):
        name,rep,arm=q['label'].split('-')
        assert name=='A' and 1<=int(rep)<=8 and q['protect']==(int(rep)>4)
        a,b=target[arm]
        assert q['inputs']==[a['input'],b['input']] and q['counts']==[a['n'],b['n']]
        # Steps contain two triples: work, decode flag, emitted token count.
        # An async scheduler can still list an idle request as decoding.
        # Require positive work and a corresponding emission for this stream.
        steps=q['steps']
        assert [sum(step[j][2] for step in steps) for j in (0,1)]==[16,16]
        position=b['n']-sum(n for _,(n,decode,_) in steps if not decode)
        positions=[]
        emitted=0
        for (work,dec,out),(n,peer_dec,_) in steps:
            if dec and work==1 and out==1:
                emitted+=1
                if n>1 and not peer_dec:
                    positions.append(position)
                    assert n==(512 if q['protect'] else 1023)
            if not peer_dec:
                position+=n
        assert position==b['n'] and emitted==15
        t=q['ms'][0]
        tpot=(t[-1]-t[0])/15
        result[arm,q['protect']].append(tpot)
        print(q['label'],512 if q['protect'] else 1023,len(positions),positions[0],positions[-1],round(tpot,2))
    print('Prior medians', {k:round(median(v),2) for k,v in result.items()})


def reversal(data,side):
    measure(data,'B',24)
    times=defaultdict(list)
    for w,log in zip(data['runs'],side['b24_mp'],strict=True):
        assert w['label']==log['label']
        arm=w['label'].split('-')[-1]
        batch=[c for c in w['calls'] if c['batch']==10]
        assert [c['id'] for c in batch]==['agent/287/2','agent/14/2']
        window=max(c['start_ms']+c['e2e_ms'] for c in batch)-min(c['start_ms'] for c in batch)
        assert abs(window-log['window_ms'])<2
        assert all(0<t<window for t,_,_ in log['mp'])
        retrieved=sorted(n for t,k,n in log['mp'] if k=='Retrieved')
        assert retrieved==([18944,23040] if arm=='default' else [15872,15872])
        for c in batch:
            times[arm,c['id']].append(c['ms'][0])
    print("Current B24, batch index 10, first token medians (ms)",
          {k:round(median(v),2) for k,v in times.items()})


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    raw=json.loads(gzip.decompress((BASE/'A10.json.gz').read_bytes()))
    evidence=json.loads((BASE/'case.json').read_bytes())
    history(evidence['prior_trace'], replay(raw,evidence))
    reversal(json.loads(gzip.decompress((BASE/'B24.json.gz').read_bytes())),evidence)
