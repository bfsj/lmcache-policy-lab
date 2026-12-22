"""Recompute and check all public paired capacity tables using the standard library."""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
CAPS = (4, 8, 10, 16, 24)
LENGTHS = {'A': (36, 20, 601679), 'B': (40, 22, 668855)}
KEYS = ('tps', 'ttft', 'tpot', 'max_gap', 'compute', 'stores')


def p95(x):
    return sorted(x)[math.ceil(.95 * len(x))-1]


def logical(counter):
    assert all(int(k)>=0 and type(v) is int and v>0 for k,v in counter.items())
    return sum(int(k)*v for k,v in counter.items())


def score(w, name, cap, rep, arm):
    n, batches, total = LENGTHS[name]
    limit = (cap*1024*3//(4*8*72))*512
    assert w['label'] == f'{name}-{rep}-{arm}'
    assert w['params'] == ({} if arm=='default' else {'lmcache.max_offload_tokens':limit})
    calls = w['calls']
    assert len(calls)==n and len({r['id'] for r in calls})==n
    assert len({r['id'].rsplit('/',1)[0] for r in calls})==16
    assert sum(r['n'] for r in calls)==total==sum(w['observed'].values())
    assert all(x>=0 for x in w['observed'].values())
    end = 0
    assert min(r['start_ms'] for r in calls)==0
    assert {r['batch'] for r in calls}==set(range(batches))
    for i in range(batches):
        b = [r for r in calls if r['batch']==i]
        assert 1<=len(b)<=2 and min(r['start_ms'] for r in b)>=end-1e-4
        end = max(r['start_ms']+r['e2e_ms'] for r in b)
    first, avg, worst = [], [], []
    for r in calls:
        events = r['ms']
        assert 2<=len(events)==len(r['counts'])<=16 and 0<events[0]<=events[-1]<=r['e2e_ms']+1e-5
        assert min(r['counts'])>=1 and sum(r['counts'])==16
        gaps = [b-a for a,b in zip(events,events[1:])]
        assert min(gaps)>=0 and 0<=r['slot']<8
        first.append(events[0])
        avg.append((events[-1]-events[0])/15)
        worst.append(max(gaps))
    return dict(name=name,gib=cap,round=rep,arm=arm,n=n,seconds=end/1000,tps=n*16000/end,
                ttft=p95(first),tpot=p95(avg),max_gap=p95(worst),stalls=sum(g>100 for g in worst),
                compute=w['observed']['local_compute'],local=w['observed']['local_cache_hit'],
                external=w['observed']['external_kv_transfer'],stores=logical(w['stored']),
                loads=logical(w['retrieved']),triggers=w['triggers'])


def measure(d, name, cap):
    assert d['name']==name and d['gib']==cap and len(d['runs'])==8
    m = d['monitor']
    assert m['external']==0 and m['samples']>=m['scored_samples']>0
    assert m['other_gpu_active'] is None or 0<=m['other_gpu_active']<=m['scored_samples']
    rows, pairs, spec = [], [], None
    for rep in range(1,5):
        default_first = (name=='A')==(rep in (1,4))
        order = ['default','quota'] if default_first else ['quota','default']
        scores, outputs = {}, {}
        for arm,w in zip(order, d['runs'][2*rep-2:2*rep]):
            current = [(r['id'],r['batch'],r['slot'],r['turn'],r['n'],r['input']) for r in w['calls']]
            if spec is None:
                spec = current
            assert spec==current, 'unpaired trace'
            outputs[arm] = [r['output'] for r in w['calls']]
            scores[arm] = score(w,name,cap,rep,arm)
            rows.append(scores[arm])
        a,b = scores['default'],scores['quota']
        same = sum(x==y for x,y in zip(outputs['default'],outputs['quota']))
        pct = {k+'_pct':(b[k]/a[k]-1)*100 for k in KEYS}
        pairs.append(dict(name=name,gib=cap,round=rep,first=order[0],equal=same,n=a['n'],**pct))
    stats = dict(name=name,gib=cap,blocks=cap*1024*3//(4*8*72),
                 equal=sum(x['equal'] for x in pairs),n=sum(x['n'] for x in pairs))
    for k in KEYS:
        values = [x[k+'_pct'] for x in pairs]
        for f in [median,min,max]:
            stats[k+'_'+f.__name__]=f(values)
    for arm in ('default','quota'):
        subset=[r for r in rows if r['arm']==arm]
        for k in ('stalls','triggers','external','compute','local','stores','loads'):
            stats[arm+'_'+k]=sum(x[k] for x in subset)
    return rows,pairs,stats,spec


def table(data):
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,data[0],lineterminator='\n')
    writer.writeheader()
    for row in data:
        writer.writerow({k:round(v,6) if type(v) is float else v for k,v in row.items()})
    return f.getvalue()


def main():
    if not __debug__:
        raise ValueError('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=ROOT/'evidence')
    p.add_argument('--write',action='store_true',help='Write CSV tables on a new replay')
    p.add_argument('--partial',action='store_true',help='Display available cells without accepting a full run')
    opts=p.parse_args()
    folder=opts.evidence
    results={'rounds':[], 'pairs':[], 'summary':[]}
    traces={}
    print('set GiB     tps change [min,max] %      TTFT %  TPOT %   compute %  stores %  same')
    for name in LENGTHS:
        for cap in CAPS:
            path=folder/f'{name}{cap}.json.gz'
            if opts.partial and not path.is_file():
                continue
            d=json.loads(gzip.decompress(path.read_bytes()))
            rounds,pairs,s,spec=measure(d,name,cap)
            assert traces.setdefault(name,spec)==spec
            results['rounds'].extend(rounds)
            results['pairs'].extend(pairs)
            results['summary'].append(s)
            print(f"{name} {cap:4d}    {s['tps_median']:+7.2f} [{s['tps_min']:+6.2f},{s['tps_max']:+6.2f}]"
                  f"  {s['ttft_median']:+7.2f} {s['tpot_median']:+7.2f}   {s['compute_median']:+7.2f}"
                  f"  {s['stores_median']:+7.2f}  {s['equal']}/{s['n']}")
    if opts.partial:
        print('Preview only. No completeness or table checks.')
        return
    assert not ({x[0].split('/')[1] for x in traces['A']} & {x[0].split('/')[1] for x in traces['B']})
    assert sum(s['n'] for s in results['summary'])==1520
    for label,data in results.items():
        path=folder/(label+'.csv')
        if opts.write:
            with path.open('w',newline='',encoding='utf8') as f:
                f.write(table(data))
        else:
            assert path.read_text(encoding='utf8')==table(data),path
    print('OK 10 cells, 40 paired rounds, 3040 calls')


if __name__=='__main__':
    main()
