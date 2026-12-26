"""Guarded real vLLM scheduler entry, with the allocator mocked and CPU only."""
import unittest
from types import SimpleNamespace as S
from unittest.mock import patch
from aggregate_scheduler import AggregateScheduler
from mixed_scheduler import AsyncScheduler

def harness(label,running,wait=0):
    sc=AggregateScheduler.__new__(AggregateScheduler)
    sc.running=[S(request_id=str(i),is_prefill_chunk=n!=-1,num_computed_tokens=n) for i,n in enumerate(running)]
    sc.get_request_counts=lambda:(len(sc.running),wait)
    sc.max_num_scheduled_tokens=1024
    sc.scheduler_config=S(long_prefill_token_threshold=0)
    sc.adaptive_long_prefill_threshold=False
    sc._mix_label=label;sc._mix_protect=label.endswith('quota')
    sc._mix_seq=0;sc._mix_pending={}
    return sc

class TestBoundary(unittest.TestCase):
    def apply(self,label,running,wait,expected,alloc):
        sc=harness(label,running,wait)
        calls=[]
        def run(s,throttle):
            calls.append((s.max_num_scheduled_tokens,s.scheduler_config.long_prefill_token_threshold,throttle))
            return S(num_scheduled_tokens=alloc,total_num_scheduled_tokens=sum(alloc.values()),preempted_req_ids=set())
        with patch.object(AsyncScheduler,'schedule',run):
            obj=sc.schedule(True)
        self.assertEqual(calls,[(*expected,True)])
        self.assertEqual(sc.max_num_scheduled_tokens,1024)
        self.assertEqual(sc.scheduler_config.long_prefill_token_threshold,0)
        self.assertEqual(sc._mix_protect,label.endswith('quota'))
        return sc._mix_pending.get(id(obj))
    def test_native_default_previous(self):
        for label,limit in [('A-1-default',0),('A-5-default',512),('A-1-quota',384)]:
            self.apply(label,[16384,-1,2000],1,(1024,limit),{'0':128,'1':1,'2':128})
    def test_late_d_first_or_last(self):
        for order in ([17300,2048,10000,-1],[-1,17300,2048,10000]):
            out=self.apply('A-5-quota',order,0,(385,128),{str(i):1 if n==-1 else 128 for i,n in enumerate(order)})
            self.assertEqual(out['prefill'],384)
    def test_new_arrival(self):
        self.apply('A-5-quota',[-1],3,(513,160),{'0':1,'1':160,'2':160,'3':160})
    def test_none_or_pure(self):
        self.assertIsNone(self.apply('A-5-quota',[],0,(1024,512),{}))
        self.apply('A-5-quota',[20224,20224],0,(1024,512),{'0':512,'1':512})
        self.apply('B-5-quota',[-1,-1,-1,-1],0,(1024,512),dict.fromkeys('0123',1))
    def test_enforcement_and_restore(self):
        sc=harness('B-6-quota',[-1,19000,11264],1)
        for f in (RuntimeError('allocator'),S(num_scheduled_tokens={'1':388},total_num_scheduled_tokens=388,preempted_req_ids=set())):
            with patch.object(AsyncScheduler,'schedule',side_effect=[f]):
                with self.assertRaises(RuntimeError):sc.schedule()
            self.assertTrue(sc._mix_protect)
            self.assertEqual(sc.max_num_scheduled_tokens,1024)
            self.assertEqual(sc.scheduler_config.long_prefill_token_threshold,0)
if __name__=='__main__':unittest.main()
