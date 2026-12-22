"""Guard only high-position prefill that competes with an ongoing decode."""
from mixed_scheduler import MixedScheduler
from mix_plan import CAP

POSITION=16384
SMALL=384


def limit(active,n_decode,running_prefill):
    if active and n_decode and max(running_prefill.values(),default=-1)>=POSITION:
        return SMALL
    return CAP


class LateScheduler(MixedScheduler):
    def schedule(self, throttle_prefills=False):
        cfg=self.scheduler_config
        if cfg.long_prefill_token_threshold!=0 or self.adaptive_long_prefill_threshold:
            raise RuntimeError("unexpected or leaked prefill configuration")
        before={r.request_id:int(r.num_computed_tokens) for r in self.running if r.is_prefill_chunk}
        active=self._mix_protect
        has_work=self._mix_label not in (None,"warm")
        bound=limit(active,len(self.running)-len(before),before) if has_work else 0
        # Both arms use vLLM's original single-request exception. Avoid applying
        # the earlier 512-in-mixed-steps policy on top of this experiment.
        self._mix_protect=False
        cfg.long_prefill_token_threshold=bound
        try:
            out=super().schedule(throttle_prefills)
            if out.total_num_scheduled_tokens:
                r=self._mix_pending[id(out)]
                r["context_before"]=before
                r["preset"]=int(cfg.long_prefill_token_threshold)
                r["late_enabled"]=active
            return out
        finally:
            self._mix_protect=active
            cfg.long_prefill_token_threshold=0
