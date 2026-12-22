"""Test online admission and one-time upload of GPU-covered prefixes."""
import json
import time
from joint_connector import JointConnector
from joint_policy import CHUNK,prompt_keys
from retention_policy import Gate,ReadOwners


class RetentionConnector(JointConnector):
    extra_arms=("window","promote","merge2k","merge")

    def start_arm(self,tracker,mode):
        super().start_arm(tracker,mode)
        if mode in self.extra_arms:
            self.gate=Gate("lru_3_4096")
            self.owners=ReadOwners()

    def coalesce(self,request,t,cfg,apc):
        mode=cfg["lmcache.lab.mode"]
        if getattr(self,"namespace",None)!=t.cache_salt:
            self.start_arm(t,mode)
        if not hasattr(t,"lab_chain"):
            # Count the arrival once, even if we yield to another request.
            t.lab_chain=list(prompt_keys(request.prompt_token_ids))
            t.max_offload_tokens=self.gate.limit(t.lab_chain)*CHUNK
            t.lab_calls=0
            t.owner_key=None
            t.holds=0
            t.wait_start=None
        if t.lab_calls:
            return False
        now=time.monotonic()
        age=0 if t.wait_start is None else now-t.wait_start
        n=0
        for k in t.lab_chain:
            if k not in self.bloom:
                break
            n+=1
        k=t.lab_chain[n-1] if n else None
        action=self.owners.decide(k,request.request_id,n*CHUNK-apc,
                                  2048 if mode=="merge2k" else 1,age)
        if action=="wait":
            if t.wait_start is None:
                t.wait_start=now
            t.holds+=1
            return True
        if action=="owner":
            t.owner_key=k
        pos=apc//self._hit_alignment_tokens*self._hit_alignment_tokens//CHUNK
        t.lab_skip=pos<len(t.lab_chain) and t.lab_chain[pos] not in self.bloom
        print("READ_OWNER "+json.dumps(dict(key=cfg["lmcache.lab.id"],action=action,
              known=n*CHUNK,apc=apc,holds=t.holds,wait_ms=age*1000,expired=action=="fallback")),flush=True)
        return False

    def request_finished(self,request,block_ids):
        t=self.request_trackers.get(request.request_id)
        if getattr(t,"owner_key",None) is not None:
            self.owners.release(t.owner_key,request.request_id)
        return super().request_finished(request,block_ids)

    def get_num_new_matched_tokens(self,request,num_computed_tokens):
        t=self._get_or_create_request_tracker(request)
        cfg=t.request_configs or {}
        if cfg.get("lmcache.lab.mode") in ("merge","merge2k"):
            if self.coalesce(request,t,cfg,num_computed_tokens):
                return None,False
        n,async_lookup=super().get_num_new_matched_tokens(request,num_computed_tokens)
        t=self.request_trackers.get(request.request_id)
        cfg=(t.request_configs or {}) if t else {}
        # Only override a skipped, synchronous, zero-result lookup. Never
        # manufacture a hit, manipulate a pending load or touch external KV.
        if (cfg.get("lmcache.lab.mode") in ("promote","merge","merge2k") and n==0 and not async_lookup
                and t.lab_skip and t.lab_calls==1 and not t.num_lmcache_hit_tokens):
            assert not self.lazy_offload
            end=min(t.num_stored_tokens,t.max_offload_tokens)//CHUNK
            pos=0
            while pos<end and t.lab_chain[pos] in self.bloom:
                pos+=1
            if pos<end:
                assert end*CHUNK<=num_computed_tokens
                t.num_stored_tokens=pos*CHUNK
                print("PROMOTION "+json.dumps(dict(key=cfg["lmcache.lab.id"],start=pos*CHUNK,
                    end=end*CHUNK,apc=num_computed_tokens)),flush=True)
        return n,async_lookup
