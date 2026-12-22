"""Run one coding window on an allocated Linux GPU. Use --plan to print commands only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from importlib.metadata import version

BENCH = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(BENCH))
from session_bench import service_groups
from session_trace import load_ids, metadata


CAPS = {"A": (10, 4, 24, 8, 16), "B": (16, 8, 24, 4, 10)}
# Hash canonical records, not gzip headers. Encoding and serving used separate environments.
SESSIONS = "d2da8dc849eb1a1279010c7400526fafc9392e1d6860fa2c66581e9eaf42e36a"


def verify_inputs(data, window):
    records = metadata(data / "corpus.json.gz")
    blob = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(blob).hexdigest() != SESSIONS:
        raise ValueError("Session manifest differs from the recorded coding trace")
    groups = service_groups(records, window)
    rows = [r for group in groups for r in group]
    sessions = {r["sid"] for r in rows}
    for sid in sessions:
        load_ids(data, records[sid])
    counts = len(groups), len(rows), sum(r["n"] for r in rows)
    if len(sessions) != 16 or counts != {"A": (20, 36, 601679), "B": (22, 40, 668855)}[window]:
        raise ValueError("Wrong window assignment")
    return counts


def jobs(args):
    for size in CAPS[args.window] if args.gib is None else [args.gib]:
        out = args.out / f"{args.window}{size}"
        py = [sys.executable, "-Bu"]
        cmd = ["flock", "-n", "-E", "73", str(args.locks / f".scheduler-gpu-{args.gpu}")]
        if args.cpus:
            cmd += ["taskset", "-c", args.cpus]
        cmd += [*py, str(BENCH / "gpu_guard.py"), "--gpu", str(args.gpu), "--host",
                "--idle", "15", "--wait", "900", "--log", str(out.with_suffix(".jsonl")),
                "--", *py, str(BENCH / "session_bench.py"), str(args.model), str(out),
                str(args.data), "--budget", "1024", "--ready-timeout", "900",
                "--windows", args.window, "--gib", str(size), "--rounds", "4"]
        yield out, cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out", "locks"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--window", choices=CAPS, required=True)
    p.add_argument("--gpu", type=int, required=True, help="Allocated physical NVML device index")
    p.add_argument("--cpus", help="Optional taskset CPU list for this window")
    p.add_argument("--gib", type=int, choices=CAPS["A"], help="Run just one fresh capacity")
    p.add_argument("--plan", action="store_true", help="Show the queue, no file or GPU checks")
    args = p.parse_args()
    if args.gpu < 0:
        p.error("GPU index must be nonnegative")
    for name in ("model", "data", "out", "locks"):
        setattr(args, name, getattr(args, name).resolve())
    queue = list(jobs(args))
    if args.plan:
        for _, cmd in queue:
            print(shlex.join(cmd))
        return
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        p.error("Use Python without -O or PYTHONOPTIMIZE")
    if not sys.platform.startswith("linux"):
        p.error("GPU collection requires Linux")
    for pkg, expected in {"vllm": "0.32.0", "lmcache": "0.5.9", "torch": "2.13.0",
                          "tokenizers": "0.23.3"}.items():
        if version(pkg).split("+")[0] != expected:
            p.error(f"Serving requires {pkg}=={expected}")
    print("Batches / requests / input tokens:", verify_inputs(args.data, args.window), flush=True)
    subprocess.run(["sha256sum", "-c", str(BENCH / "model.sha256")], cwd=args.model, check=True)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    args.locks.mkdir(mode=0o700, parents=True, exist_ok=True)
    for out, _ in queue:
        if any(out.with_suffix(ext).exists() for ext in ("", ".log", ".jsonl")):
            p.error(f"Refusing to reuse {out}. Specify a new output directory.")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", LMCACHE_TRACK_USAGE="false")
    for name in ("PYTHONPATH", "VLLM_CPU_OMP_THREADS_BIND", "VLLM_WORKER_MULTIPROC_METHOD"):
        env.pop(name, None)
    if env.get("LAB_LMCACHE_ROOT"):
        env["LAB_LMCACHE_ROOT"] = str(Path(env["LAB_LMCACHE_ROOT"]).resolve(strict=True))
    for out, cmd in queue:
        print(out.name, flush=True)
        with out.with_suffix(".log").open("x", encoding="utf8") as log:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(cmd, cwd=BENCH, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, umask=0o077)


if __name__ == "__main__":
    main()
