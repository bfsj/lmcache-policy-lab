"""vLLM 0.32.0 + LMCache 0.5.9. Lab-only selector after a real lookup."""
import json

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector


class AfterHitConnector(LMCacheMPConnector):
    def choose(self, mode, n, request):
        if mode not in ("read", "decline", "threshold"):
            raise ValueError(mode)
        return n > 0 and (mode == "read" or (mode == "threshold" and n >= 1024)), {}

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        n, asynchronous = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if n is None:
            return n, asynchronous
        tracker = self._get_request_tracker(request.request_id)
        cfg = tracker.request_configs or {}
        key = cfg.get("lmcache.lab.id")
        mode = cfg.get("lmcache.lab.mode", "read")
        if not key:
            return n, asynchronous
        take, observation = self.choose(mode, n, request)
        print("POST_HIT " + json.dumps(dict(key=key, mode=mode, local=num_computed_tokens,
                                              available=n, accepted=n if take else 0, **observation)), flush=True)
        # Leave the hit range intact. The upstream update_state_after_alloc
        # frees the full lookup range when no external slots are requested.
        return (n, asynchronous) if take else (0, False)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        tracker = self._get_request_tracker(request.request_id)
        key = (tracker.request_configs or {}).get("lmcache.lab.id")
        result = super().update_state_after_alloc(request, blocks, num_external_tokens)
        if key:
            print("ALLOCATED " + json.dumps(dict(key=key, external=num_external_tokens)), flush=True)
        return result
