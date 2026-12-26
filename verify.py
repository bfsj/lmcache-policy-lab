"""Run policy tests and offline checks for the public replay tables."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*args):
    print("Checking", *args, flush=True)
    subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    run("-m", "unittest", "discover", "-s", ".", "-v")
    run("experiments/test_policy.py")
    run("experiments/verify.py")
    run("experiments/replication/verify.py")
    run("experiments/capacity/test_capacity.py")
    run("experiments/capacity/verify.py")
    run("experiments/capacity/case.py")
    run("experiments/mooncake/test_policy.py")
    run("experiments/mooncake/verify.py")
    run("experiments/joint-write/verify.py")
    run("experiments/bench/test_aggregate_plan.py")
    run("experiments/joint-write/step-budget/verify.py")
    run("experiments/hot-prefix/verify.py")
    run("experiments/async-read/verify.py")
    run("summarize_load.py", "results/20261215-load")
    run("audit_deep.py", "results/20261215-replay")
