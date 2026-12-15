"""Bounded admission for LMCache's pre-lookup decision. No knowledge of residency."""
from collections import OrderedDict
from hashlib import blake2b
from struct import pack
from threading import Lock

PREFIX = "lmcache.hint.first_chunk_digest"
CHAIN = "lmcache.hint.prefix_digests"
COMPUTED = "lmcache.hint.engine_computed_tokens"


def digest(prompt_ids, chunk_size):
    if len(prompt_ids) < chunk_size:
        return None
    payload = pack(f"<{chunk_size}I", *prompt_ids[:chunk_size])
    return blake2b(payload, digest_size=16).hexdigest()


def hints(prompt_ids, chunk_size, depth=8):
    # Hash complete prefixes incrementally. Never send the original IDs to this policy.
    if not 1 <= depth <= 8 or chunk_size < 1:
        raise ValueError("Invalid depth or chunk size")
    state = blake2b(digest_size=16)
    values = []
    for i in range(min(len(prompt_ids)//chunk_size, depth)):
        state.update(pack(f"<{chunk_size}I", *prompt_ids[i*chunk_size:(i+1)*chunk_size]))
        values.append(state.hexdigest())
    return {CHAIN: values}


def valid(key):
    return isinstance(key, str) and len(key)==32 and all(c in "0123456789abcdef" for c in key)


class LookupGate:
    def __init__(self, capacity=256, minimum=1):
        if type(capacity) is not int or capacity < 0 or type(minimum) is not int or minimum < 1:
            raise ValueError("capacity >= 0 and minimum >= 1 must be integers")
        self.capacity = capacity
        self.minimum = minimum
        self.recent = OrderedDict()
        self.lock = Lock()

    def decide(self, model, chunk, tokens, config):
        cfg = config or {}
        if cfg.get("lmcache.skip_load", False):
            return False, "forced"
        local = cfg.get(COMPUTED, 0)
        if type(local) is not int or local < 0 or local > tokens:
            # Unknown hints should not suppress an otherwise valid lookup.
            return True, "invalid_hint"
        keys = cfg.get(CHAIN, [cfg.get(PREFIX)])
        unseen = False
        if (self.capacity and isinstance(keys,list) and 0 < len(keys) <= 8
                and all(valid(k) for k in keys) and chunk > 0):
            identities = [(model, chunk, i, k) for i,k in enumerate(keys[:tokens//chunk])]
            pos = local // chunk
            with self.lock:
                if pos < len(identities):
                    unseen = identities[pos] not in self.recent
                for identity in identities:
                    self.recent[identity] = None
                    self.recent.move_to_end(identity)
                    if len(self.recent) > self.capacity:
                        self.recent.popitem(last=False)
        if tokens - local < self.minimum:
            return False, "below_minimum"
        if unseen:
            return False, "unseen"
        return True, "probe"
