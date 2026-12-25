"""One ongoing decoder, one cache-only 4K/16K prompt plus a single suffix token."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "bench"
ARMS = ("serial", "native", "single")
OLD_TOTAL = 32
TRIGGER = 4
NEW_TOTAL = 8


def order(r):
    j = ((r - 1) // 2) % 3
    labels = ARMS[j:] + ARMS[:j]
    return labels if r % 2 else labels[::-1]


def inputs(n, r):
    rng = random.Random(61103 + n + 100000 * r)
    return [rng.randrange(200, 14500) for _ in range(n)] + [19]


def key(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def current(root, label, mode):
    temp = root / "next-mode.json"
    temp.write_text(json.dumps(dict(label=label, mode=mode)))
    temp.replace(root / "current.json")


async def reset(s, url):
    async with s.post(
        url + "/reset_prefix_cache?reset_external=false&reset_running_requests=false"
    ) as r:
        r.raise_for_status()
        assert (await r.json())["success"]


async def active(session, url, ids, salt, trigger):
    from runtime import parse_event

    body = dict(
        model="bench",
        prompt=ids,
        temperature=0,
        ignore_eos=True,
        max_tokens=OLD_TOTAL,
        stream=True,
        return_token_ids=True,
        stream_options={"include_usage": True},
        cache_salt=salt,
        kv_transfer_params={"lmcache.max_offload_tokens": 0},
    )
    events = []
    usage = None
    wall = time.time_ns()
    start = time.perf_counter_ns()
    count = 0
    done = False
    async with session.post(url + "/v1/completions", json=body) as res:
        res.raise_for_status()
        async for raw in res.content:
            t = (time.perf_counter_ns() - start) / 1e6
            if not raw.startswith(b"data:"):
                continue
            msg = raw[5:].strip().decode()
            tokens = parse_event(msg)
            if tokens is None:
                done = True
                break
            if tokens:
                count += len(tokens)
                events.append([t, tokens])
                if count == TRIGGER:
                    trigger.set()
            usage = json.loads(msg).get("usage") or usage
    assert done and usage["prompt_tokens"] == len(ids)
    assert usage["completion_tokens"] == count == OLD_TOTAL and len(events) == OLD_TOTAL
    return dict(
        start_ns=wall, events=events, e2e_ms=(time.perf_counter_ns() - start) / 1e6, usage=usage
    )


@contextmanager
def trace(profile):
    if profile:
        import torch

        torch.cuda.nvtx.range_push("kv-window")
        time.sleep(0.4)
    try:
        yield
    finally:
        if profile:
            time.sleep(0.6)
            torch.cuda.nvtx.range_pop()


async def drive(a, url, sock, port):
    import aiohttp
    from gpu_pairs import metrics
    from runtime import complete
    from session_bench import clear, count

    sizes = (16384,) if a.trace else (4096, 16384)
    with (a.out / "events.jsonl").open("x") as fout:

        def emit(kind, **values):
            print(
                json.dumps(dict(kind=kind, **values), separators=(",", ":")), file=fout, flush=True
            )

        async with (
            aiohttp.ClientSession(
                connector=aiohttp.UnixConnector(path=str(sock), limit=0, force_close=True),
                timeout=aiohttp.ClientTimeout(total=180),
            ) as s,
            aiohttp.ClientSession() as mp,
        ):
            current(a.out, "warm", "native")
            await complete(
                s, url, dict(id="warm", token_ids=[41] * 1025, max_tokens=4), time.perf_counter()
            )
            await asyncio.sleep(0.8)
            for r in range(1, a.rounds + 1):
                for n in sizes[:: 1 if r % 2 else -1]:
                    current(a.out, "seed", "native")
                    await clear(s, url, mp, port)
                    salt = key([n, r])
                    ids = inputs(n, r)
                    old = inputs(256, r)
                    req = dict(id="revisit", token_ids=ids, max_tokens=NEW_TOTAL)
                    before = await metrics(s, url)
                    seed = await complete(s, url, req, time.perf_counter(), dict(cache_salt=salt))
                    sources = await count(s, url, before, n + 1)
                    assert sources["local_compute"] == n + 1, sources
                    emit("seed", n=n, r=r, prompt=key(ids), row=seed, sources=sources)
                    await asyncio.sleep(0.8)
                    with trace(a.trace):
                        for mode in order(r):
                            label = f"b{n}-r{r}-{mode}"
                            current(a.out, label, mode)
                            await reset(s, url)
                            before = await metrics(s, url)
                            trigger = asyncio.Event()
                            old_task = asyncio.create_task(active(s, url, old, salt, trigger))
                            await asyncio.wait_for(trigger.wait(), timeout=25)
                            received = await complete(
                                s,
                                url,
                                req,
                                time.perf_counter(),
                                dict(
                                    cache_salt=salt,
                                    kv_transfer_params={"lmcache.max_offload_tokens": 0},
                                ),
                            )
                            finished = await old_task
                            diff = await count(s, url, before, n + 1 + len(old))
                            emit(
                                "pair",
                                label=label,
                                mode=mode,
                                r=r,
                                n=n,
                                src=diff,
                                prompt=key(ids),
                                active_prompt=key(old),
                                old=finished,
                                new=received,
                            )
                            print(
                                label,
                                diff,
                                "new TTFT",
                                round(received["events"][0][0], 3),
                                "old max gap",
                                round(
                                    max(
                                        y[0] - x[0]
                                        for x, y in zip(finished["events"], finished["events"][1:])
                                    ),
                                    3,
                                ),
                                flush=True,
                            )
                            assert diff == dict(
                                local_compute=len(old) + 1,
                                local_cache_hit=0,
                                external_kv_transfer=n,
                            ), diff
                            await asyncio.sleep(0.1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=6, choices=(1, 2, 4, 6))
    parser.add_argument("--trace", action="store_true")
    a = parser.parse_args()
    if a.trace:
        a.rounds = 1
        if not (a.out / "activity.so").is_file():
            parser.error("Run capture.py to build the CUPTI collector first")
    if not __debug__:
        parser.error("Run without -O so all integrity checks execute.")
    a.model, a.out = a.model.resolve(), a.out.resolve()
    a.out.mkdir(exist_ok=True, parents=True)
    if any(path.name != "activity.so" for path in a.out.iterdir()):
        parser.error("Choose a fresh output folder")
    assert __debug__ and BASE.is_dir()
    sys.path.insert(0, str(BASE))
    from runtime import executable, free_port, metadata, save, service, vllm_args
    from server import start

    os.environ.update(MP_TRACE_PATH=str(a.out), MP_TIMELINE=str(int(a.trace)))
    versions = {k: version(k) for k in ("lmcache", "torch", "vllm")}
    assert (
        versions["vllm"].split("+")[0] == "0.32.0" and versions["lmcache"].split("+")[0] == "0.5.9"
    )
    save(
        a.out / "plan.json",
        dict(
            model=metadata(a.model),
            versions=versions,
            rounds=a.rounds,
            trace=a.trace,
            trigger=TRIGGER,
            main=OLD_TOTAL,
            other=NEW_TOTAL,
        ),
    )
    wrapper = [sys.executable, "-Bu", str(HERE / "instrument.py")]
    launcher = [*wrapper, "mp", executable("lmcache")]
    with start(a.out / "mp.log", "default", host_gb=4, launcher=launcher) as kv:
        kv["kv_connector_extra_config"].update(
            {"lmcache.mp.eager_prefetch": False, "lmcache.mp.lazy_offload": False}
        )
        kv["kv_connector_module_path"] = "read_connector"
        args = json.loads((a.out / "mp.log").read_bytes().splitlines()[0])
        mp_port = args[args.index("--http-port") + 1]
        port = free_port()
        cmd = [*wrapper, "worker", *vllm_args(a.model, port, 1024, 17408, 4, True)]
        cmd += [
            "--kv-cache-memory-bytes",
            str(32768 * 147456),
            "--kv-transfer-config",
            json.dumps(kv),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            sock = Path(tmp) / "worker.sock"
            with service(cmd, port, a.out / "engine.log", private_socket=sock, timeout=700) as url:
                asyncio.run(drive(a, url, sock, mp_port))
                if a.trace:
                    (a.out / "flush").touch()
                    for role in ("worker", "mp"):
                        flag = a.out / (role + ".done")
                        for _ in range(400):
                            if flag.is_file() and flag.stat().st_size:
                                break
                            time.sleep(0.1)
                        assert flag.read_text().endswith(" 0"), (role, flag.read_text())
    print("END", time.time(), flush=True)


if __name__ == "__main__":
    main()
