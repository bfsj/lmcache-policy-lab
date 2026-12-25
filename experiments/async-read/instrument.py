"""Experiment-only instrumentation; no files in the engine installation change."""

import json
import os
import runpy
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(os.environ.get("MP_TRACE_PATH", "."))
PROFILE = os.getenv("MP_TIMELINE") == "1"


def current():
    return json.loads((ROOT / "current.json").read_bytes())


def record(owner, **data):
    with (ROOT / (owner + ".jsonl")).open("a") as f:
        print(json.dumps(dict(pid=os.getpid(), t_ns=time.time_ns(), **data)), file=f)


@contextmanager
def marker(name):
    if PROFILE:
        import torch

        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if PROFILE:
            torch.cuda.nvtx.range_pop()


def install():
    import threading

    import lmcache.lmcache_native as native
    from lmcache.v1.multiprocess.object_group_transfer import dispatch
    from lmcache.v1.platform.base.cache_context import BaseCacheContext

    # The CUDA direct-copy fast path ignores the staging batch_size argument.
    # Preserve original block indices there by slicing only its chunk_range.
    tls = threading.local()

    def trace_route(name, fn):
        def wrap(*args, **kwargs):
            if getattr(tls, "path", None) is not None:
                lo, hi = kwargs["chunk_range"]
                if name == "run_direct_transfer" and tls.single:
                    for index in range(lo, hi):
                        tls.path.append((name, index, index + 1))
                        fn(*args, **dict(kwargs, chunk_range=(index, index + 1)))
                    return
                tls.path.append((name, lo, hi))
            return fn(*args, **kwargs)

        return wrap

    for route in ("run_direct_transfer", "run_object_group_transfer_plan", "run_staged_loop"):
        setattr(dispatch, route, trace_route(route, getattr(dispatch, route)))
    orig = BaseCacheContext.transfer_object_group

    def submit(self, block_ids_gpu, memory_objs, **kw):
        if PROFILE:
            from collector import enable

            enable("mp")
        if kw["direction"] != native.TransferDirection.H2D:
            return orig(self, block_ids_gpu, memory_objs, **kw)
        cfg = current()
        original = kw["batch_size"]
        if cfg["mode"] == "single":
            kw["batch_size"] = 1
        size = sum(x.get_size() for x in memory_objs if x is not None)
        tls.path = []
        tls.single = cfg["mode"] == "single"
        start = time.time_ns()
        try:
            with marker("mp-copy:" + cfg["label"]):
                result = orig(self, block_ids_gpu, memory_objs, **kw)
            end = time.time_ns()
            path = tls.path
        finally:
            tls.path = None
        record(
            "mp-timing",
            **cfg,
            submitted_ns=start,
            returned_ns=end,
            native_batch=original,
            transfer_batch=kw["batch_size"],
            chunks=len(memory_objs),
            bytes=size,
            skip=kw["skip_first_n_tokens"],
            path=path,
        )
        return result

    BaseCacheContext.transfer_object_group = submit


if __name__ == "__main__":
    # Make the connector importable by vLLM spawn workers.
    os.environ["PYTHONPATH"] = (
        str(Path(__file__).resolve().parent) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    if sys.argv[1] == "mp":
        install()
    sys.argv = sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name="__main__")
