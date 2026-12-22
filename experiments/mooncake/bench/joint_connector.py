"""Single-writer, cold-namespace experiment for LMCache 0.5.9 MP on vLLM 0.32."""
import json

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from joint_policy import Admission, ARMS, Bloom, CHUNK, prompt_keys


class JointConnector(LMCacheMPConnector):
    extra_arms = ()

    def start_arm(self, tracker, mode):
        self.namespace = tracker.cache_salt
        policy = "joint" if mode in self.extra_arms else mode
        self.gate = Admission("freq" if policy in ("write","joint") else "all")
        self.bloom = Bloom() if policy in ("query","joint") else None

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        t = self._get_or_create_request_tracker(request)
        cfg = t.request_configs or {}
        name = cfg.get("lmcache.lab.id")
        if not name:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        mode = cfg["lmcache.lab.mode"]
        # This experiment has one scheduler, no pre-existing entries, external
        # writers, eager prefetch or partial chunks. Never trust an arbitrary
        # client-provided salt to imply an empty prefix cache in production.
        if mode not in ARMS+self.extra_arms or not t.cache_salt or self._eager_prefetch or self._save_unfull_chunk:
            raise ValueError("Unexpected MP mode")
        if getattr(self,"namespace",None) != t.cache_salt:
            self.start_arm(t, mode)
        if not hasattr(t,"lab_chain"):
            # Include the policy and hashing cost inside the measured service.
            t.lab_chain = (list(prompt_keys(request.prompt_token_ids))
                           if mode != "default" else None)
            if mode in ("write","joint")+self.extra_arms:
                t.max_offload_tokens = self.gate.limit(t.lab_chain)*CHUNK
            t.lab_skip = False
            t.lab_calls = 0
            aligned = num_computed_tokens // self._hit_alignment_tokens * self._hit_alignment_tokens
            pos = aligned // CHUNK
            if self.bloom is not None and pos < len(t.lab_chain):
                t.lab_skip = t.lab_chain[pos] not in self.bloom
        t.lab_calls += 1
        if t.lab_skip:
            # Match a healthy, empty suffix lookup. No pending remote job or locks.
            t.num_vllm_hit_tokens = num_computed_tokens // self._hit_alignment_tokens * self._hit_alignment_tokens
            t.num_stored_tokens = t.num_vllm_hit_tokens // CHUNK * CHUNK
            n, asynchronous = 0, False
        else:
            n, asynchronous = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if n is not None:
            print("JOINT_DECISION "+json.dumps(dict(key=name, mode=mode, apc=num_computed_tokens,
                hit=n,skip=t.lab_skip,cap=t.max_offload_tokens,calls=t.lab_calls)),flush=True)
        return n, asynchronous

    def build_connector_meta(self, scheduler_output):
        meta = super().build_connector_meta(scheduler_output)
        for item in meta.requests:
            if item.direction != "STORE":
                continue
            key = (item.request_configs or {}).get("lmcache.lab.id")
            if not key:
                continue
            t = self._get_request_tracker(item.request_id)
            assert t.cache_salt == self.namespace
            a,b = item.op.start,item.op.end
            assert a%CHUNK == b%CHUNK == 0
            assert t.max_offload_tokens is None or b <= t.max_offload_tokens
            if self.bloom is not None:
                assert b//CHUNK <= len(t.lab_chain)
                # Mark before publishing metadata. Failed/evicted entries are
                # false positives only. The MP server still verifies every hit.
                for k in t.lab_chain[a//CHUNK:b//CHUNK]:
                    self.bloom.add(k)
        return meta
