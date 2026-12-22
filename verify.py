"""Run policy tests and offline checks for both generations of experiments."""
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
    run("summarize_load.py", "results/20261215-load")
    run("audit_deep.py", "results/20261215-replay")
