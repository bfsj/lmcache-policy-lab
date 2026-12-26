"""Run stock vLLM + LMCache without the study scheduler or a write limit.
The client alone cycles over two sets at widths two/four in a separate server."""
from pathlib import Path
import os,sys
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'bench'))
import session_bench as sb
from held import OFFSETS
assert OFFSETS=={'A':208,'B':240}
sb.WINDOWS.update(dict(A=208,B=240,X=208,Y=240))
def groups(records,name,crossover=False):
    assert not crossover
    return list(sb.groups(records,sb.WINDOWS[name],16,slots=8,width=2 if name in 'AB' else 4))
def design(names,rounds):
    assert names=='ABXY' and rounds==4
    for i,seq in enumerate(('ABYX','BXAY','XYBA','YAXB'),1):
        for g in seq:yield g,i,'default'
sb.service_groups=groups
sb.runs=design
sys.argv.extend(['--windows','ABXY','--ready-timeout','900','--budget','1024','--rounds','4'])
assert not os.getenv('MIX_EVIDENCE')
sb.main()
