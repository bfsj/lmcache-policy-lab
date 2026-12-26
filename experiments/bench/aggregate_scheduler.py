"""Plug-in for the mixed-step A/B experiment. No vLLM source edits."""
from time import perf_counter
from mixed_scheduler import MixedScheduler
from aggregate_plan import allocation, mapping, tag

class AggregateScheduler(MixedScheduler):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        if self.max_num_running_reqs!=4:
            raise ValueError('only tested with 4 executing slots')
        self._mix_map=mapping()
    def schedule(self,throttle_prefills=False):
        begin=perf_counter()
        cfg=self.scheduler_config
        orig=self.max_num_scheduled_tokens
        if orig!=1024 or cfg.long_prefill_token_threshold!=0 or self.adaptive_long_prefill_threshold:
            raise RuntimeError('unexpected or leaked scheduler state')
        running,waiting=self.get_request_counts()
        before={r.request_id:int(r.num_computed_tokens) for r in self.running if r.is_prefill_chunk}
        n_decode=len(self.running)-len(before)
        arm=tag(self._mix_label)
        rule=allocation(arm,n_decode,len(before)+waiting,max(before.values(),default=-1))
        protect=self._mix_protect
        try:
            self._mix_protect=False
            cfg.long_prefill_token_threshold=rule.per_request
            self.max_num_scheduled_tokens=rule.step_limit
            chosen=perf_counter()
            out=super().schedule(throttle_prefills)
            if out.total_num_scheduled_tokens:
                r=self._mix_pending[id(out)]
                dec=set(r['decode'])
                pre=sum(n for i,n in r['work'].items() if i not in dec)
                if pre>rule.input_ceiling or sum(r['work'].values())>rule.step_limit:
                    raise RuntimeError((pre,rule,r))
                r.update(context_before=before,preset=rule.per_request,late_enabled=protect,
                         policy=arm,total_limit=rule.step_limit,input_ceiling=rule.input_ceiling,
                         prefill=pre,budget_us=(chosen-begin)*1e6)
            return out
        finally:
            self.max_num_scheduled_tokens=orig
            cfg.long_prefill_token_threshold=0
            self._mix_protect=protect
