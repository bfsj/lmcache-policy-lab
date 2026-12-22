"""Experimental vLLM 0.32 scheduler for one asynchronous, non-speculative text service."""
import json
import os
from pathlib import Path
from time import perf_counter, time
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from mix_plan import BASE, assignments, call_native, decide


class MixedScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.scheduler_config
        if (not cfg.async_scheduling or not cfg.enable_chunked_prefill
                or cfg.policy != "fcfs" or self.max_num_scheduled_tokens != BASE
                or cfg.long_prefill_token_threshold or self.adaptive_long_prefill_threshold
                or self.vllm_config.speculative_config is not None
                or self.parallel_config.pipeline_parallel_size != 1):
            raise RuntimeError("unsupported scheduler settings for this trial")
        self._mix_map = assignments()
        self._mix_label, self._mix_protect = None, False
        self._mix_seq, self._mix_pending = 0, {}
        self._mix_steps = Path(os.environ["MIX_EVIDENCE"]).open("x", buffering=1)
        self._mix_write("config", budget=self.max_num_scheduled_tokens,
                        asynchronous=bool(cfg.async_scheduling), base=cfg.long_prefill_token_threshold)

    def _mix_write(self, event, **payload):
        print(json.dumps(dict(event=event, label=self._mix_label, wall=time(), mono=perf_counter(),
                              **payload), separators=(",", ":")), file=self._mix_steps)

    def add_request(self, request):
        label, enabled = self._mix_map[request.cache_salt]
        if label != self._mix_label:
            if any(self.get_request_counts()) or self._mix_pending:
                raise RuntimeError("the previous window has not drained")
            self._mix_label, self._mix_protect = label, enabled
        super().add_request(request)
        self._mix_write("add", rid=request.request_id, length=request.num_prompt_tokens,
                        salt=request.cache_salt, protect=enabled,
                        quota=(request.kv_transfer_params or {}).get("lmcache.max_offload_tokens"))

    def schedule(self, throttle_prefills=False):
        start = perf_counter()
        current, waiting = self.get_request_counts()
        decode = [r.request_id for r in self.running if not r.is_prefill_chunk]
        cap = decide(self._mix_protect, len(decode), current, waiting)
        selected = perf_counter()
        out = call_native(self, cap, super().schedule, throttle_prefills)
        host_end = perf_counter()
        if out.total_num_scheduled_tokens:
            self._mix_seq += 1
            work = dict(out.num_scheduled_tokens)
            if cap and max(work.values()) > cap:
                raise RuntimeError("the requested prefill bound was exceeded")
            if id(out) in self._mix_pending:
                raise RuntimeError("duplicate scheduler output")
            self._mix_pending[id(out)] = dict(seq=self._mix_seq, start=start,
                decide_us=(selected-start)*1e6, schedule_us=(host_end-start)*1e6,
                running=current, waiting=waiting, decode=decode, cap=cap, work=work,
                preempted=sorted(out.preempted_req_ids or ()))
        return out

    def update_from_output(self, scheduler_output, model_runner_output, *args, **kwargs):
        result = super().update_from_output(scheduler_output, model_runner_output, *args, **kwargs)
        context = self._mix_pending.pop(id(scheduler_output), None)
        if context:
            emitted = {i.request_id:len(i.new_token_ids) for b in result.values()
                       for i in b.outputs if i.new_token_ids}
            self._mix_write("done", emitted=emitted, **context)
        return result
