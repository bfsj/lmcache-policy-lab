"""CPU contract tests. Replace only the vLLM entry point, never the budget logic."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "bench"))
from session_budget import Budget, MIB
from session_replay import groups


class NativeStub:
    def schedule(self, throttle_prefills=False):
        threshold = self.scheduler_config.long_prefill_token_threshold
        self.observed.append(threshold)
        if self.fail:
            raise RuntimeError("simulated scheduling failure")
        return SimpleNamespace(total_num_scheduled_tokens=1, num_scheduled_tokens={"d": 1},
                               preempted_req_ids=[])

    def get_request_counts(self):
        return len(self.running), 0


def engine(position, *, decode=True, active=True, fail=False, label="A-5-quota"):
    module = "vllm.v1.core.sched.async_scheduler"
    with patch.dict(sys.modules, {module: SimpleNamespace(AsyncScheduler=NativeStub)}):
        from late_scheduler import LateScheduler
    obj = object.__new__(LateScheduler)
    obj.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
    obj.adaptive_long_prefill_threshold = False
    obj._mix_label, obj._mix_protect = label, active
    obj._mix_seq, obj._mix_pending = 0, {}
    obj.observed, obj.fail = [], fail
    obj.running = [SimpleNamespace(request_id="p", num_computed_tokens=position, is_prefill_chunk=True)]
    if decode:
        obj.running.append(SimpleNamespace(request_id="d", is_prefill_chunk=False))
    return obj


class PolicyTests(unittest.TestCase):
    def test_whole_block_quota(self):
        self.assertEqual(Budget().params(8), {"lmcache.max_offload_tokens": 6656})
        self.assertEqual(Budget().params(0), {})
        self.assertEqual(Budget(host_bytes=72 * MIB).params(1), {})
        with self.assertRaises(ValueError):
            Budget(numerator=5, denominator=4)

    def test_closed_loop_grouping(self):
        records = [{"ends": [10, 20], "keys": []} for _ in range(5)]
        batches = list(groups(records, 0, 5, slots=5, width=2))
        self.assertEqual([len(g) for g in batches], [2, 2, 1, 2, 2, 1])
        self.assertEqual([r["turn"] for g in batches for r in g], [0] * 5 + [1] * 5)

    def test_threshold_and_restoration(self):
        for position, decode, active, expected in (
            (16383, True, True, 512),
            (16384, False, True, 512),
            (16384, True, True, 384),
            (20000, True, False, 512),
        ):
            with self.subTest(position=position, decode=decode, active=active):
                obj = engine(position, decode=decode, active=active)
                out = obj.schedule()
                self.assertEqual(obj.observed, [expected])
                self.assertEqual(obj._mix_pending[id(out)]["preset"], expected)
                self.assertEqual(obj.scheduler_config.long_prefill_token_threshold, 0)
                self.assertEqual(obj._mix_protect, active)

    def test_warmup_and_failures(self):
        warm = engine(17000, label="warm")
        warm.schedule()
        self.assertEqual(warm.observed, [0])
        obj = engine(17000, fail=True)
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            obj.schedule()
        self.assertEqual(obj.scheduler_config.long_prefill_token_threshold, 0)
        self.assertTrue(obj._mix_protect)
        self.assertFalse(obj._mix_pending)


if __name__ == "__main__":
    unittest.main()
