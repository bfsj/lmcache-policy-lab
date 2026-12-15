"""Loaded via lmcache server --kv-load-policy plugin:RecentPrefixPolicy."""
from collections import Counter
import json

from lmcache.v1.multiprocess.kv_load_policy import KVLoadPolicy
from policy import LookupGate


class RecentPrefixPolicy(KVLoadPolicy):
    def __init__(self, configs):
        super().__init__(configs)
        self.gate = LookupGate(configs.get("recent_capacity", 256), configs.get("min_new_tokens", 1))
        self.audit = Counter() if configs.get("audit_lookup") else None

    def should_load(self, ctx):
        load, reason = self.gate.decide(ctx.model_name, ctx.chunk_size, ctx.num_lookup_tokens,
                                        ctx.request_configs)
        if self.audit is not None:
            self.audit[reason] += 1
            print("LOOKUP_DECISIONS " + json.dumps(self.audit, sort_keys=True), flush=True)
        return load
