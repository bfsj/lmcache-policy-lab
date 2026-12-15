import unittest
from concurrent.futures import ThreadPoolExecutor

from policy import LookupGate, CHAIN, COMPUTED, digest, hints
from offline import replay


class TestPolicy(unittest.TestCase):
    def test_residual(self):
        g = LookupGate(32)
        a = hints([1,2,3,4],2)
        b = hints([1,2,3,5],2)
        self.assertEqual(a[CHAIN][0], digest([1,2],2))
        self.assertEqual(g.decide("m",2,4,a),(False,"unseen"))
        self.assertTrue(g.decide("m",2,4,a)[0])
        self.assertFalse(g.decide("m",2,4,{**b,COMPUTED:2})[0])
        self.assertTrue(g.decide("m",2,4,{**b,COMPUTED:2})[0])
        self.assertFalse(g.decide("other",2,4,b)[0])
        self.assertTrue(g.decide("m",2,4,{CHAIN:[],COMPUTED:2})[0])

    def test_overrides_and_limits(self):
        g = LookupGate(2,512)
        for cfg in ({}, {CHAIN:["bad"]}, {CHAIN:None},{CHAIN:"bad"}, {COMPUTED:1025}):
            self.assertTrue(g.decide("m",512,1024,cfg)[0])
        self.assertFalse(g.decide("m",512,1024,{"lmcache.skip_load":True})[0])
        self.assertFalse(g.decide("m",512,1024,{COMPUTED:513})[0])
        self.assertTrue(g.decide("m",512,1024,{COMPUTED:512})[0])
        with self.assertRaises(ValueError):
            LookupGate(-1)
        self.assertTrue(g.decide("m",512,2048,{CHAIN:["a"*32],COMPUTED:512})[0])
        self.assertEqual(len(hints(range(99),1)[CHAIN]),8)

    def test_eviction_and_concurrency(self):
        g = LookupGate(2)
        def lookup(x):
            return g.decide("m",1,1,hints([x],1))[0]
        with ThreadPoolExecutor(8) as executor:
            self.assertEqual(list(executor.map(lookup,[1]*100)).count(False),1)
        for x in [2,3,1]:
            self.assertFalse(lookup(x))
        self.assertEqual(len(g.recent),2)

    def test_skipped_real_hits_count_as_loss(self):
        rows = [dict(input_length=512,hash_ids=[k]) for k in (1,2,1)]
        result = replay(rows,3,{"default":None, "next1":LookupGate(1)})
        self.assertEqual(result["policies"]["default"]["reused_tokens"],512)
        self.assertEqual(result["policies"]["next1"]["lost_tokens"],512)
        self.assertEqual(result["policies"]["next1"]["lost_hit_requests"],1)
