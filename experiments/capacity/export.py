"""Validate one completed benchmark and export just the timing and counters."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'bench'))
from session_replay import groups, WINDOWS
from session_trace import load_ids, metadata
from session_budget import Budget


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def digest(value):
    return sha256(json.dumps(value).encode()).hexdigest()


def option(cmd, key):
    return cmd[cmd.index('--' + key) + 1]


def checked_plan(root, name, gib):
    plan = json.loads((root/'plan.json').read_bytes())
    assert plan['model'] == 'Qwen3-4B' and plan['step_budget'] == 1024
    assert not plan['cpu'] and not plan['smoke']
    assert plan['windows'] == name and plan['rounds'] == 4
    assert plan['host_bytes'] == gib * (1024 ** 3)
    assert plan['block_bytes'] == 72 * (1024 ** 2)
    mp = (root/'mp.log').read_bytes()
    cmd = json.loads(mp.splitlines()[0])
    assert option(cmd, 'eviction-policy') == 'LRU'
    assert float(option(cmd, 'l1-size-gb')) == gib
    assert option(cmd, 'chunk-size') == '512'
    with (root/'engine.log').open('rb') as f:
        engine = json.loads(f.readline())
    for k, v in [('dtype','bfloat16'), ('max-model-len','24576'), ('max-num-seqs','4'),
                 ('max-num-batched-tokens','1024'), ('gpu-memory-utilization','0.72')]:
        assert option(engine, k) == v
    for k in ('--enable-prefix-caching','--enforce-eager','--enable-chunked-prefill'):
        assert k in engine
    conf = json.loads(option(engine, 'kv-transfer-config'))
    assert conf['kv_connector'] == 'LMCacheMPConnector' and conf['kv_role'] == 'kv_both'
    extra = conf['kv_connector_extra_config']
    assert extra['lmcache.mp.eager_prefetch'] is False
    assert extra['lmcache.mp.port'] == int(option(cmd, 'port'))
    return plan, mp


def monitor(root, plan, windows):
    """Accept the archived container monitor or the public GPU guard."""
    records = lines(root.with_suffix('.jsonl'))
    assert records[-1]['phase'] == 'end'
    run = [r for r in records if r['phase'] == 'run']
    assert run
    # Preserve orphaned NVML samples during shutdown. Only accept a PID
    # already attributed to this child at the same memory size immediately
    # before it exited, strictly after the last request finished.
    late = []
    assert all(r['gpu'] == plan['gpu'] for r in run)
    assert not records[-1]['processes']
    idx = run[0].get('index')
    for i,r in enumerate(run):
        assert r.get('index') == idx
        if r['external']:
            assert i>0 and r['t']>windows[-1]['end'] and 'host_candidates' in r
            # A single draining process may stay visible in several successive
            # NVML polls after its /proc entry disappears.
            prev = run[i-1-len(late)]
            assert i>len(late) and not prev['external']
            assert set(map(str, r['external'])) == set(r['processes'])
            for pid,size in r['processes'].items():
                assert prev['host_candidates'].get(pid) and prev['processes'][pid]==size
                assert int(pid) in prev['draining_host_pids']
            late.append(dict(after_last_s=round(r['t']-windows[-1]['end'],3),
                             previous_owner_draining=True,process_count=len(r['external'])))
            continue
        assert not late or not r['processes'], 'new activity after a shutdown sample'
        if 'host_candidates' in r:
            assert r['processes'] == r['cards'][str(idx)]['nvml_pid_bytes']
            assert len(r['processes']) <= len(r['local_gpu_children'])
            assert all(r['host_candidates'].get(h) for h in r['processes'])
            assert all(int(k) in r['child_pids'] for k in r['local_gpu_children'])
    assert run[0]['t'] <= windows[0]['start'] and run[-1]['t'] >= windows[-1]['end']
    ts = [x['t'] for x in run]
    gaps = [b-a for a,b in zip(ts,ts[1:])]
    assert min(gaps) > 0
    scored = [r for r in run if any(w['start'] <= r['t'] <= w['end'] for w in windows)]
    assert all(any(w['start'] <= r['t'] <= w['end'] for r in scored) for w in windows)
    other = None
    if idx is not None and all(r.get('host',{}).get('cards') for r in scored):
        other = sum(any(c['compute_count'] for i,c in enumerate(r['host']['cards']) if i!=idx)
                    for r in scored)
    return dict(samples=len(run),max_gap_ms=round(max(gaps)*1000,2),
                external=sum(bool(r['external']) for r in scored),unclassified_on_exit=late,
                scored_samples=len(scored),other_gpu_active=other,device=run[0]['device'])


def export(root, corpus, name, gib):
    plan, mp = checked_plan(root, name, gib)
    sessions = metadata(corpus/'corpus.json.gz')
    spec = list(groups(sessions, WINDOWS[name], 16, slots=8, width=2))
    ids = {r['sid']:load_ids(corpus,sessions[r['sid']]) for group in spec for r in group}
    features = {r['uid']:digest(ids[r['sid']][:r['n']]) for group in spec for r in group}
    budget = Budget(host_bytes=plan['host_bytes'], block_bytes=plan['block_bytes'])
    windows, batches = lines(root/'windows.jsonl'), lines(root/'batches.jsonl')
    assert len(windows)==len(plan['runs'])==8 and len(batches)==len(spec)*8
    result = dict(name=name,gib=gib,versions=plan['versions'],monitor=monitor(root,plan,windows),runs=[])
    last = 0
    for j,w in enumerate(windows):
        assert [w['name'], w['rep'], w['arm']] == plan['runs'][j]
        assert w['clear']['status']=='ok' and w['clear']['cleared']['tier']=='l1'
        assert sha256(('slots-v1/'+w['label']).encode()).hexdigest()==w['namespace']
        expect = budget.params(8) if w['arm']=='quota' else {}
        calls = []
        for b,expected in enumerate(spec):
            batch = batches[j*len(spec)+b]
            assert batch['label']==w['label'] and len(batch['rows'])==len(expected)
            for row,r in zip(batch['rows'], expected):
                assert row['id']==r['uid'] and row['input_hash']==features[r['uid']]
                assert row['batch']==b and row['params']==expect and row['input_tokens']==r['n']
                assert all(row[k]==r[k] for k in ('turn','cycle','slot'))
                assert row['usage']['completion_tokens']==16 and row['usage']['prompt_tokens']==r['n']
                events = row['events']
                counts = [len(e[1]) for e in events]
                assert 2<=len(events)<=16 and min(counts)>0 and sum(counts)==16
                tokens = [token for e in events for token in e[1]]
                calls.append(dict(batch=b,id=r['uid'],turn=r['turn'],slot=r['slot'],n=r['n'],
                                  start=row['monotonic_start'],e2e_ms=row['e2e_ms'],input=features[r['uid']],
                                  output=digest(tokens),counts=counts,ms=[e[0] for e in events]))
        assert w['requests']==len(calls)
        base = min(c['start'] for c in calls)
        for c in calls:
            c['start_ms'] = 1000*(c.pop('start')-base)
        lo,hi = w['mp_range']
        assert last<=lo<hi<=len(mp)
        last = hi
        log = mp[lo:hi]
        stored = Counter(map(int,re.findall(rb'Stored (\d+) of \d+ requested tokens',log)))
        retrieved = Counter(map(int,re.findall(rb'Retrieved (\d+) tokens',log)))
        assert sum(stored.values()) and b'Traceback (most recent call last)' not in log
        result['runs'].append(dict(label=w['label'],params=expect,calls=calls,observed=w['observed'],
                         stored=stored,retrieved=retrieved,triggers=log.count(b'triggering eviction')))
    return result


def main():
    if not __debug__:
        raise ValueError('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('corpus',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    plan=json.loads((a.root/'plan.json').read_bytes())
    name,gib=plan['windows'],plan['host_bytes']//1024**3
    data=export(a.root,a.corpus,name,gib)
    a.dest.mkdir(exist_ok=True,parents=True)
    path=a.dest/f'{name}{gib}.json.gz'
    with path.open('xb') as f:
        f.write(gzip.compress(json.dumps(data,separators=(',',':'),sort_keys=True).encode(),mtime=0))
    print(path.name, data['monitor'])


if __name__=='__main__':
    main()
