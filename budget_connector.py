"""Experimental post-lookup rule. Single GPU, no APC or speculative decoding."""
from after_hit import AfterHitConnector
from load_budget import reserve, retrieve


class BudgetConnector(AfterHitConnector):
    def on_new_request(self, request):
        if not hasattr(self, "active"):
            self.active = {}
        self.active[request.request_id] = (request, None)
        return super().on_new_request(request)

    def request_finished(self, request, block_ids):
        self.active.pop(request.request_id, None)
        return super().request_finished(request, block_ids)

    def choose(self, mode, n, request):
        chunk = self.scheduler_adapter.lmcache_tokens_per_chunk
        budget = self._vllm_config.scheduler_config.max_num_batched_tokens
        key = request.request_id
        if key not in self.active:
            raise RuntimeError("Missing admission event")
        work = sum(reserve(r.num_prompt_tokens, r.num_computed_tokens, hit, chunk)
                   for k,(r,hit) in self.active.items() if k!=key)
        work += max(1,request.num_prompt_tokens-n)
        if mode=="budget":
            take = retrieve(n, work, budget, chunk)
        else:
            take,_ = super().choose(mode,n,request)
        self.active[key] = (request,n if take else 0)
        return take, dict(live=len(self.active),work=work,budget=budget,chunk=chunk)
