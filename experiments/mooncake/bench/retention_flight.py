"""One scheduler, fixed read-only seed set. No import side effects on LMCache."""
import json
import time

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from joint_policy import prompt_keys,CHUNK


class FlightConnector(LMCacheMPConnector):
    def get_num_new_matched_tokens(self,request,num_computed_tokens):
        t=self._get_or_create_request_tracker(request)
        cfg=t.request_configs or {}
        if cfg.get("lmcache.lab.seed"):
            if getattr(self,"namespace",None)!=t.cache_salt:
                self.namespace=t.cache_salt
                self.keys=set()
                self.owners={}
            self.keys.update(prompt_keys(request.prompt_token_ids))
            return super().get_num_new_matched_tokens(request,num_computed_tokens)
        key=cfg.get("lmcache.lab.id")
        if not key:
            return super().get_num_new_matched_tokens(request,num_computed_tokens)
        mode=cfg["lmcache.lab.mode"]
        assert t.cache_salt==self.namespace and mode in ("base","index","long","all")
        assert not self._eager_prefetch and not self._save_unfull_chunk and not self.lazy_offload
        if not hasattr(t,"flight_max"):
            t.max_offload_tokens=0
            t.flight_key=None
            t.flight_max=0
            if mode!="base":
                for k in prompt_keys(request.prompt_token_ids):
                    if k not in self.keys:
                        break
                    t.flight_key=k
                    t.flight_max+=CHUNK
            t.flight_rpc=False
            t.wait_begin=None
            t.wait_ms=0
            t.holds=0
            t.expired=False
        skip=False
        if mode!="base" and not t.flight_rpc:
            now=time.monotonic()
            remaining=t.flight_max-num_computed_tokens
            skip=remaining<=0
            if not skip and (mode=="all" or (mode=="long" and remaining>=2048)):
                owner=self.owners.setdefault(t.flight_key,request.request_id)
                if owner!=request.request_id:
                    if t.wait_begin is None:
                        t.wait_begin=now
                    if now-t.wait_begin<.5:
                        t.holds+=1
                        return None,False
                    t.expired=True
            if t.wait_begin is not None:
                t.wait_ms=(now-t.wait_begin)*1000
        if skip:
            t.num_vllm_hit_tokens=num_computed_tokens//self._hit_alignment_tokens*self._hit_alignment_tokens
            t.num_stored_tokens=t.num_vllm_hit_tokens//CHUNK*CHUNK
            n,asynchronous=0,False
        else:
            t.flight_rpc=True
            n,asynchronous=super().get_num_new_matched_tokens(request,num_computed_tokens)
        if n is not None:
            print("JOINT_DECISION "+json.dumps(dict(key=key,mode=mode,cap=0,apc=num_computed_tokens,
                hit=n,skip=skip,known=t.flight_max,holds=t.holds,wait_ms=t.wait_ms,expired=t.expired)),flush=True)
        return n,asynchronous

    def request_finished(self,request,block_ids):
        t=self.request_trackers.get(request.request_id)
        k=getattr(t,"flight_key",None)
        if k is not None and self.owners.get(k)==request.request_id:
            self.owners.pop(k)
        return super().request_finished(request,block_ids)
