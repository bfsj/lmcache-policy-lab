"""CPU checks; no installed vLLM needed."""
import unittest
from collections import Counter
from aggregate_plan import *
class Tests(unittest.TestCase):
    def test_baselines(self):
        for d in range(5):
            for p in range(5-d):
                for c in (-1,0,16383,16384,20000):
                    self.assertEqual(allocation('native',d,p,c),Rule(0,1024,1024))
                    self.assertEqual(allocation('default',d,p,c),Rule(512,1024,1024))
                    self.assertEqual(allocation('previous',d,p,c),Rule(384 if d and c>=16384 else 512,1024,1024))
                    a=allocation('aggregate',d,p,c)
                    if d*p:
                        self.assertLessEqual(a.per_request*p,a.input_ceiling)
                        self.assertEqual(a.input_ceiling+d,a.step_limit)
                        self.assertEqual(a.per_request%16,0)
                    else:self.assertEqual(a.step_limit,1024)
    def test_share(self):
        self.assertEqual(allocation('aggregate',1,3,16256),Rule(160,512,513))
        self.assertEqual(allocation('aggregate',1,3,16384),Rule(128,384,385))
        self.assertEqual(allocation('aggregate',2,1,16384),Rule(384,384,386))
    def test_order(self):
        labels=mapping()
        self.assertEqual(len(labels),33)
        self.assertEqual(Counter(tag(x[0]) for x in labels.values()),Counter(dict(warm=1,**{a:8 for a in ARMS})))
        for g in 'AB':
            for j in range(4):
                self.assertEqual(sorted(tag(f'{k}-{i}-{a}') for k,i,a in runs('AB',8) if k==g and (i-1)%4==j),sorted(ARMS))
    def test_bad(self):
        with self.assertRaises(ValueError):allocation('unknown',1,1,1)
        with self.assertRaises(ValueError):allocation('native',-1,1,1)
if __name__=='__main__':unittest.main()
