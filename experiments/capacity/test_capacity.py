"""Check measurement boundaries and reject silent pairing errors."""
import gzip
import json
import unittest
from copy import deepcopy

from verify import ROOT, measure, p95, score


class TestCapacity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(gzip.decompress((ROOT/'evidence'/'A10.json.gz').read_bytes()))

    def test_nearest_rank(self):
        self.assertEqual(p95(list(range(1,37))),35)
        self.assertEqual(p95(list(range(1,41))),38)

    def test_sse_coalescing(self):
        w = deepcopy(self.data['runs'][0])
        before = score(w,'A',10,1,'default')
        # The last two generated IDs can arrive in one stream event.
        # Bounds from first to last are unchanged. Never invent a timestamp.
        for c in w['calls']:
            self.assertEqual(len(c['ms']),16)
            c['ms'].pop(-2)
            c['counts'][-2:] = [2]
        after = score(w,'A',10,1,'default')
        for k in ('ttft','tpot','tps'):
            self.assertEqual(before[k],after[k])
        w['calls'][0]['counts'][-1] = 1
        with self.assertRaises(AssertionError):
            score(w,'A',10,1,'default')

    def test_reject_mismatch(self):
        for key,value in (('input','bad'),('id','bad'),('slot',19),('n',1)):
            with self.subTest(key=key):
                d=deepcopy(self.data)
                d['runs'][1]['calls'][0][key]=value
                with self.assertRaises(AssertionError):
                    measure(d,'A',10)

    def test_quota_and_order(self):
        for bad in ('quota','order','foreign','incomplete'):
            with self.subTest(bad=bad):
                d=deepcopy(self.data)
                if bad=='quota':
                    d['runs'][1]['params']['lmcache.max_offload_tokens']=7168
                elif bad=='order':
                    d['runs'][0],d['runs'][1]=d['runs'][1],d['runs'][0]
                elif bad=='foreign':
                    d['monitor']['external']=1
                else:
                    d['runs'].pop()
                with self.assertRaises(AssertionError):
                    measure(d,'A',10)


if __name__=='__main__':
    unittest.main()
