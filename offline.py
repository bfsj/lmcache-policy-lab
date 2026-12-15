"""Serial decision replay on anonymous FAST'25 blocks. No timing or model simulation."""
import argparse
from collections import Counter, OrderedDict
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

from policy import LookupGate, PREFIX, CHAIN, COMPUTED

HERE = Path(__file__).resolve().parent
BLOCK = 512


def dataset(root, name, meta, download):
    path = root / (name + "_trace.jsonl.gz")
    if download and not path.exists():
        raw = urllib.request.urlopen(meta["url"], timeout=60).read()
        if hashlib.sha256(raw).hexdigest() != meta["source_sha256"]:
            raise ValueError("Upstream source SHA256 mismatch")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(raw, mtime=0))
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != meta["source_sha256"]:
        raise ValueError("Local file failed SHA256 check")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != meta["requests"]:
        raise ValueError("Invalid request count")
    return sorted(rows, key=lambda row: row["timestamp"])


def replay(rows, pages, policies, local_pages=0):
    # Isolate lookup selection: after each request write/touch every complete prefix
    # in the same order for every arm. This is not LMCache's actual concurrent LRU.
    pool = OrderedDict()
    local = OrderedDict()
    counts = {label:Counter(probes=0, skipped=0, lost_hit_requests=0,
                            reused_tokens=0, lost_tokens=0, empty_probes=0) for label in policies}
    eligible = 0
    for row in rows:
        n = row["input_length"] // BLOCK
        if not n:
            continue
        blocks = row["hash_ids"][:n]
        if len(blocks) != n:
            raise ValueError("Short hash chain")
        # Opaque source block IDs already identify each 512-token segment.
        chain = []
        key = b""
        for block in blocks:
            key = hashlib.blake2b(key + int(block).to_bytes(8, "little"),digest_size=16).digest()
            chain.append(key)
        covered = 0
        for key in chain:
            if key not in local:
                break
            covered += 1
        choices = {}
        if covered < n:
            eligible += 1
            for label, gate in policies.items():
                cfg = {COMPUTED:covered*BLOCK, PREFIX:chain[0].hex()}
                if label.startswith("next"):
                    cfg[CHAIN] = [k.hex() for k in chain[:8]]
                choices[label] = gate is None or gate.decide("qwen3",BLOCK,BLOCK*n,cfg)[0]
        hits = 0
        for key in chain[covered:]:
            if key not in pool:
                break
            hits += BLOCK
        for label, probe in choices.items():
            stats = counts[label]
            stats["probes"] += int(probe)
            stats["skipped"] += int(not probe)
            stats["lost_hit_requests"] += int(not probe and hits > 0)
            stats["empty_probes"] += int(probe and hits == 0)
            stats["lost_tokens" if not probe else "reused_tokens"] += hits
        for key in chain:
            pool[key] = None
            pool.move_to_end(key)
            if len(pool) > pages:
                pool.popitem(last=False)
            if local_pages:
                local[key] = None
                local.move_to_end(key)
                if len(local) > local_pages:
                    local.popitem(last=False)
    return dict(requests=len(rows), eligible=eligible, host_blocks=pages,
                gpu_blocks=local_pages, policies=counts)


class Native:
    """Pass each simulated decision through the installed LMCache plugin factory."""
    def __init__(self, capacity, minimum=1):
        from lmcache.v1.multiprocess.kv_load_policy import create_kv_load_policy, KVLoadContext
        self.context = KVLoadContext
        self.plugin = create_kv_load_policy("DEFAULT" if capacity is None else "plugin:RecentPrefixPolicy",
                                            {"recent_capacity":capacity, "min_new_tokens":minimum})
        self.index = 0

    def decide(self, model, chunk, tokens, config):
        self.index += 1
        ctx = self.context(str(self.index), model, chunk, tokens, config)
        return self.plugin.should_load(ctx), None


def run(root, download=False, native=False):
    meta = json.loads((HERE/"traces.json").read_bytes())
    output = {}
    policy = Native if native else LookupGate
    for name, source in meta.items():
        rows = dataset(root, name, source, download)
        output[name] = [replay(rows, pages, {
            "default":Native(None) if native else None, "min1024":policy(0,1024), "recent16":policy(16),
            "recent256":policy(256), "next256":policy(256),
            "next2048":policy(2048)
        }, local) for pages,local in ((64,0),(512,0),(2048,0),(512,16),(512,64),(2048,64))]
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=HERE/"data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--native", action="store_true")
    args = p.parse_args()
    results = run(args.data, args.download, args.native)
    if args.check:
        if results != json.loads((HERE/"results/serial.json").read_bytes()):
            raise SystemExit("Result mismatch")
        print("Recomputed both datasets and all capacity/policy combinations.")
    else:
        print(json.dumps(results,indent=2))
