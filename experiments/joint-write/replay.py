"""Run the four conditions against the same vLLM/LMCache service."""
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import mix_plan
import session_bench
from held import OFFSETS


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: python replay.py MODEL NEW_OUTPUT_DIR CORPUS_DIR")
    if OFFSETS != {"A": 208, "B": 240}:
        raise ValueError("The paired test requires the two held-out windows")
    session_bench.WINDOWS.update(OFFSETS)
    session_bench.runs = mix_plan.runs
    original = session_bench.vllm_args

    def with_recorder(*args, **kwargs):
        return [*original(*args, **kwargs), "--scheduler-cls", "late_scheduler.LateScheduler"]

    session_bench.vllm_args = with_recorder
    os.environ["MIX_EVIDENCE"] = str(Path(sys.argv[2]).resolve() / "steps.jsonl")
    # The driver indexes the two scheduler conditions with 1..4 and 5..8.
    sys.argv.extend(["--ready-timeout", "900", "--budget", "1024", "--rounds", "8"])
    session_bench.main()


if __name__ == "__main__":
    main()
