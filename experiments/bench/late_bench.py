"""Late prefill test. Reuse the preset-vs-experimental order and quota for every request."""
import direct_bench,session_bench

if __name__=="__main__":
    original=session_bench.vllm_args
    # Same driver and 512 preset. Change only the scheduler under test.
    import os,sys
    from pathlib import Path
    if sys.argv[4:]!=["--ready-timeout","900","--budget","1024"]:
        raise ValueError("frozen deployment settings")
    os.environ["MIX_EVIDENCE"]=str(Path(sys.argv[2]).resolve()/"steps.jsonl")
    session_bench.vllm_args=lambda *a,**kw:[*original(*a,**kw),"--scheduler-cls","late_scheduler.LateScheduler"]
    session_bench.runs=direct_bench.runs
    session_bench.main()
