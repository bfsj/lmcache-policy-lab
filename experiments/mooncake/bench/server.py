"""LMCache MP launched in a separate process and bound to loopback only."""
from contextlib import contextmanager
from pathlib import Path
import json
from runtime import executable, free_port, service


@contextmanager
def start(out, arm, cpu_only=False, host_gb=4, *, launcher=None):
    port = free_port()
    http = free_port()
    while http == port:
        http = free_port()
    cmd = [executable("lmcache"), "server", "--host", "127.0.0.1", "--port", str(port),
           "--http-host", "127.0.0.1", "--http-port", str(http), "--chunk-size", "512",
           "--l1-size-gb", "1" if cpu_only else str(host_gb), "--eviction-policy", "LRU"]
    if launcher is not None:
        cmd = [*launcher,*cmd[1:]]
    with service(cmd, http, out, path="/openapi.json", timeout=120):
        yield dict(kv_connector="LMCacheMPConnector",
                   kv_connector_module_path="lmcache.integration.vllm.lmcache_mp_connector",
                   kv_role="kv_both",
                   kv_connector_extra_config={"lmcache.mp.host":"grpc://127.0.0.1",
                                              "lmcache.mp.port":port, "lmcache.mp.chunk_size":512})
