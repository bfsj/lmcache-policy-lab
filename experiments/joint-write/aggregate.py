"""Run the fixed four-arm comparison, using identical server and client settings."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench'))
import aggregate_plan,session_bench
from held import OFFSETS
def main():
    if len(sys.argv)!=5:raise SystemExit('aggregate.py MODEL OUTPUT CORPUS WIDTH')
    width=int(sys.argv.pop())
    assert width in (2,4) and OFFSETS=={'A':208,'B':240}
    session_bench.WINDOWS.update(OFFSETS)
    session_bench.runs=aggregate_plan.runs
    original=session_bench.vllm_args
    def args(*a,**kw):
        return [*original(*a,**kw),'--scheduler-cls','aggregate_scheduler.AggregateScheduler']
    session_bench.vllm_args=args
    old=session_bench.groups
    def grouped(*a,**kw):
        assert kw['width']==2 and kw['slots']==8
        return old(*a,**dict(kw,width=width))
    session_bench.groups=grouped
    os.environ['MIX_EVIDENCE']=str(Path(sys.argv[2]).resolve()/'steps.jsonl')
    print('protocol p0-v1',width,aggregate_plan.ARMS,flush=True)
    sys.argv.extend(['--ready-timeout','900','--budget','1024','--rounds','8'])
    session_bench.main()
if __name__=='__main__':main()
