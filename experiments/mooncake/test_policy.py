"""CPU checks of policy and connector hooks. There is no GPU or LMCache daemon."""
from collections import Counter
import contextlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from joint_policy import Admission, prompt_keys
from retention_policy import WindowGate, ReadOwners
from retention_gpu import schedule


class ConnectorBase:
    def _get_or_create_request_tracker(self, req):
        return self.request_trackers[req.request_id]

    def request_finished(self, req, blocks):
        self.request_trackers.pop(req.request_id)
        return True


# Tests use the connector's actual skip, promotion, retry and release code.
# An unexpected delegation to backend lookup should fail in the stub.
MP = "lmcache.integration.vllm.lmcache_mp_connector"
with patch.dict(sys.modules, {MP: SimpleNamespace(LMCacheMPConnector=ConnectorBase)}):
    from retention_connector import RetentionConnector


def setup():
    tracker = SimpleNamespace(cache_salt="trial", num_lmcache_hit_tokens=0, request_configs={
        "lmcache.lab.id": "example", "lmcache.lab.mode": "merge"})
    req = SimpleNamespace(request_id="q1", prompt_token_ids=[10]*512 + [20]*512)
    hook = RetentionConnector()
    hook._hit_alignment_tokens = 16
    hook._save_unfull_chunk = hook._eager_prefetch = hook.lazy_offload = False
    hook.request_trackers = {"q1": tracker}
    hook.start_arm(tracker, "merge")
    return hook, tracker, req


class PolicyTests(unittest.TestCase):
    def test_frequency_admission_counts_rejections(self):
        gate = Admission("freq")
        self.assertEqual(gate.limit([3, 4]), 0)
        self.assertEqual(gate.limit([3, 5]), 1)
        self.assertEqual(gate.limit([3, 4]), 2)

    def test_suffix_cannot_be_used_alone(self):
        first = list(prompt_keys([1]*512 + [9]*512 + [8]*11))
        second = list(prompt_keys([2]*512 + [9]*512))
        self.assertEqual(len(first), 2)
        self.assertNotEqual(first[-1], second[-1])
        gate = WindowGate(3, 3)
        self.assertEqual([gate.limit(r) for r in ([1, 2], [1, 3], [1, 2], [1, 2])], [0, 0, 1, 2])
        gate.limit([4, 5, 6])
        self.assertEqual(gate.limit([1, 2]), 0)
        self.assertEqual(len(gate.counts), 3)

    def test_read_owner_timeout_and_release(self):
        owners = ReadOwners()
        self.assertEqual(owners.decide(1, "a", 512, 2048, 0), "independent")
        self.assertEqual(owners.decide(1, "b", 2048, 2048, 0), "owner")
        self.assertEqual(owners.decide(1, "a", 2048, 2048, .2), "wait")
        self.assertEqual(owners.decide(1, "a", 0, 1, .3), "independent")
        self.assertEqual(owners.decide(1, "c", 2048, 2048, .5), "fallback")
        owners.release(1, "c")
        self.assertEqual(owners.decide(1, "a", 2048, 2048, 0), "wait")
        owners.release(1, "b")
        self.assertEqual(owners.decide(1, "a", 2048, 2048, 0), "owner")

    def test_retry_counts_once_and_rechecks_apc(self):
        hook, tracker, req = setup()
        first, _ = prompt_keys(req.prompt_token_ids)
        hook.bloom.add(first)
        hook.owners.decide(first, "previous", 512, 1, 0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(hook.get_num_new_matched_tokens(req, 0), (None, False))
            self.assertEqual(hook.get_num_new_matched_tokens(req, 512), (0, False))
        self.assertEqual(hook.gate.inner.counts[first], 1)
        self.assertEqual(tracker.holds, 1)
        self.assertEqual(tracker.num_stored_tokens, 512)
        self.assertEqual(tracker.max_offload_tokens, 0)

    def test_promote_first_unknown_block_without_host_hit(self):
        hook, tracker, req = setup()
        prefix = list(prompt_keys(req.prompt_token_ids))
        for _ in range(2):
            self.assertEqual(hook.gate.limit(prefix), 0)
        hook.bloom.add(prefix[0])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(hook.get_num_new_matched_tokens(req, 1024 - 16), (0, False))
        # At 1008 tokens APC, only the first complete block is covered and
        # already known. Leave that stored position unchanged.
        self.assertEqual(tracker.num_stored_tokens, 512)
        hook, tracker, req = setup()
        for _ in range(2):
            hook.gate.limit(prefix)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(hook.get_num_new_matched_tokens(req, 512), (0, False))
        self.assertEqual(tracker.num_stored_tokens, 0)
        self.assertEqual(tracker.max_offload_tokens, 1024)
        self.assertTrue(tracker.lab_skip)

    def test_balanced_orders(self):
        for flight, combo in ((False, False), (True, False), (False, True)):
            for label in ("half", "late"):
                order = [arm for name, _, arm in schedule(flight, combo) if name == label]
                self.assertEqual(len(order), 16)
                self.assertTrue(all(len(set(order[j::4])) == 4 for j in range(4)))
                self.assertEqual(len(Counter((x, y) for i, (x, y) in enumerate(
                    zip(order, order[1:])) if i%4 != 3)), 12)


if __name__ == "__main__":
    unittest.main()
