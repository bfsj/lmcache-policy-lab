from pathlib import Path
import unittest

from budget_study import inputs, ORDERS, SHAPES
from load_budget import reserve, retrieve
from replay_first import cases


class TestBudget(unittest.TestCase):
    def test_exact_budget_and_one_over(self):
        self.assertFalse(retrieve(512,512,1024,512))
        self.assertTrue(retrieve(512,513,1024,512))
        self.assertTrue(retrieve(2048,10,1024,512))
        self.assertFalse(retrieve(0,4096,1024,512))

    def test_pending_prompts_and_decode(self):
        self.assertEqual(reserve(769,0,None,512),257)
        self.assertEqual(reserve(769,0,0,512),769)
        self.assertEqual(reserve(769,0,512,512),257)
        self.assertEqual(reserve(769,650,512,512),119)
        self.assertEqual(reserve(769,772,512,512),1)

    def test_no_lookahead_on_tails(self):
        self.assertEqual(len(set(ORDERS)),6)
        for rep in range(6):
            for w,k in SHAPES:
                short=list(inputs(rep,w,k,17))
                long=list(inputs(rep,w,k,257))
                self.assertEqual(sum(h==512 for h,_ in short),k)
                for (n,a),(m,b) in zip(short,long):
                    self.assertEqual(n,m)
                    self.assertEqual(a["token_ids"],b["token_ids"][:n+17])
                    self.assertEqual(a["max_tokens"],32)

    def test_prior_disagreements(self):
        source=Path(__file__).parent/"results/20261215-load/hit-01/bursts.jsonl"
        rows=cases(source)
        self.assertEqual(sum(not c["control"] for c in rows),74)
        self.assertEqual(sum(c["control"] for c in rows),24)
        self.assertTrue(all(len(c["ids"])==c["n"]+16+c["step"] for c in rows))
