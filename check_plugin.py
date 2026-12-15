"""Use the installed LMCache class factory on CPU; no local stubs or weights."""
from importlib.metadata import version
from lmcache.v1.multiprocess.kv_load_policy import KVLoadContext, create_kv_load_policy

from policy import COMPUTED, hints


def check():
    cfg = {"recent_capacity": 2048}
    default = create_kv_load_policy("DEFAULT",cfg)
    gate = create_kv_load_policy("plugin:RecentPrefixPolicy",cfg)
    a = hints([2]*512+[3]*512,512)
    b = hints([2]*512+[5]*512,512)
    rows = [a,a,{**b,COMPUTED:512},{**b,COMPUTED:512},{},{"lmcache.skip_load":True}]
    def run(p):
        return [p.should_load(KVLoadContext(str(i),"qwen3",512,1024,x)) for i,x in enumerate(rows)]
    actual = [run(default),run(gate)]
    if actual != [[True,True,True,True,True,False],[False,True,False,True,True,False]]:
        raise ValueError(actual)
    print(version("lmcache"), "DEFAULT and RecentPrefixPolicy:", actual)


if __name__ == "__main__":
    check()
