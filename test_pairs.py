import unittest
from gpu_pairs import examples, parse_sources


class TestMetrics(unittest.TestCase):
    def test_sources(self):
        text = ('vllm:prompt_tokens_by_source_total{engine="0",source="external_kv_transfer"} 512.0\n'
                'vllm:prompt_tokens_by_source_total{source="local_compute",engine="0"} 17.0\n'
                'vllm:external_prefix_cache_hits_total{engine="0"} 1024.0\n')
        self.assertEqual(parse_sources(text),dict(local_compute=17,external_kv_transfer=512,local_cache_hit=0))

    def test_matched_prefix(self):
        for local in (False,True):
            for size in (1,2,4):
                (_,x),(_,y) = examples(size,0,local)
                shared = next(i for i,(a,b) in enumerate(zip(x,y)) if a!=b)
                self.assertEqual(shared,512 if local else size*512)
