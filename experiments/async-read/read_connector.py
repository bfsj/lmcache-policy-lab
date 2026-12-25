"""Native asynchronous retrieval and a same-future synchronous ablation."""

import time

from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector as Native

from instrument import PROFILE, current, marker, record


class LMCacheMPConnector(Native):
    def start_load_kv(self, forward_context, **kwargs):
        if PROFILE:
            from collector import enable

            enable("worker")
        meta = self._get_connector_metadata()
        ids = [r.request_id for r in meta.requests if r.direction == "RETRIEVE"]
        if not ids:
            return super().start_load_kv(forward_context, **kwargs)
        cfg = current()
        t0 = time.time_ns()
        with marker("mp-engine:" + cfg["label"]):
            result = super().start_load_kv(forward_context, **kwargs)
            submitted = time.time_ns()
            if cfg["mode"] == "serial":
                for rid in ids:
                    future, _ = self.worker_adapter.retrieve_futures[rid]
                    # Wait for the same GPU completion event as native. The
                    # future remains tracked for native error handling.
                    if not future.wait(timeout=90):
                        raise TimeoutError("H2D completion timeout")
        returned = time.time_ns()
        if not hasattr(self, "_audit"):
            self._audit = {}
        for rid in ids:
            self._audit[rid] = dict(
                **cfg,
                start_ns=t0,
                submit_ns=submitted,
                return_ns=returned,
                future=type(self.worker_adapter.retrieve_futures[rid][0]).__name__,
            )
        return result

    def get_finished(self, finished_req_ids):
        result = super().get_finished(finished_req_ids)
        for rid in result[1] or ():
            info = getattr(self, "_audit", {}).pop(rid, None)
            if info:
                record("worker-timing", **info, observed_ns=time.time_ns())
        return result
