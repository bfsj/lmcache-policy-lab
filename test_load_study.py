import unittest
from collections import Counter
from itertools import permutations

from audit_load import timing, compare
from load_study import design, expected, request
from mixed_study import examples, ORDERS, ARMS


class TestBursts(unittest.TestCase):
    def test_counts_and_source_ledger(self):
        self.assertEqual(sum(w for _,_,w in design("branch")),234)
        self.assertEqual(sum(w for _,_,w in design("hit")),312)
        for mode in ("branch","hit"):
            for arm in ("default","gate") if mode=="branch" else ("read","decline"):
                totals=expected(mode,"measure",arm,2048,8)
                row=request(mode,3,2048,8,0)
                self.assertEqual(sum(totals.values()),8*len(row["token_ids"]))
                self.assertEqual(totals["external_kv_transfer"],16384 if arm=="read" else 0)
                self.assertEqual(totals["local_cache_hit"],4096 if mode=="branch" else 0)

    def test_holdout(self):
        self.assertEqual(set(ORDERS),set(permutations(ARMS)))
        def prefix(r):
            return Counter(tuple(t["token_ids"][:n]) for n,t in examples(r))
        for r in range(6):
            self.assertEqual(prefix(r),prefix(-1))
            self.assertEqual(sum(n for n,_ in examples(r)),13312)
            self.assertEqual(sum(n for n,_ in examples(r) if n>=1024),12288)
            self.assertTrue(all(len(req["token_ids"])==n+257 for n,req in examples(r)))

    def test_stream_clocks(self):
        row=dict(events=[[10,[11]],[16,[12,13]]],usage={"completion_tokens":3},
                 prep_ms=.5,lag_ms=2,e2e_ms=17)
        t=timing(row)
        self.assertEqual((t["ttft_ms"],t["tpot_ms"],t["last_ms"],t["scheduled_ttft_ms"]),
                         (10.5,3,16.5,12))
        self.assertEqual(t["merged_events"],1)
        self.assertFalse(t["first_merged"])
        with self.assertRaises(ValueError):
            timing(dict(row,events=[[10,[11]],[11,[12]]]))

    def test_deltas_and_output(self):
        def sample(x,i):
            return dict(ttft_ms=x,tpot_ms=1,last_ms=x+1,scheduled_ttft_ms=x,ids=[1,i])
        a=[[sample(n,2)] for n in (100,200,400)]
        b=[[sample(n,3)] for n in (170,400,355)]
        report=compare((a,b))
        self.assertEqual(report["first_difference"],{2:3})
        self.assertEqual(report["ttft_ms"]["paired_median"],70)
        self.assertEqual(report["ttft_ms"]["wins"],1)
