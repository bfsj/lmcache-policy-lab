"""Admission and client-side negative lookup hints for one isolated namespace."""
from collections import Counter
from hashlib import blake2b
from struct import pack

CHUNK = 512
ARMS = ("default", "write", "query", "joint")


def prompt_keys(ids):
    """Identity of a complete logical prefix, not a free-standing KV block."""
    h = blake2b(digest_size=16)
    for i in range(0, len(ids)-CHUNK+1, CHUNK):
        h.update(pack("<512I", *ids[i:i+CHUNK]))
        yield int.from_bytes(h.digest(), "little")


class Sketch:
    """4 rows of independent hash slices, saturating counters in bytes."""
    def __init__(self, bits=14, period=32768):
        self.bits = bits
        self.width = 1 << bits
        self.mask = self.width - 1
        self.rows = [bytearray(self.width) for _ in range(4)]
        self.period = period
        self.n = 0
        self.halve = bytes(i//2 for i in range(256))

    def observe(self, key):
        value = 15
        for row in self.rows:
            i = key & self.mask
            key >>= self.bits
            if row[i] < 15:
                row[i] += 1
            value = min(value, row[i])
        self.n += 1
        if self.n == self.period:
            self.n = 0
            self.rows = [r.translate(self.halve) for r in self.rows]
        return value


class Admission:
    """Return a contiguous prefix limit. Count even declined chunks."""
    def __init__(self, rule):
        self.rule = rule
        self.counter = Counter() if rule == "exact2" else None
        self.sketch = Sketch() if rule in ("freq", "extend", "floor4") else None
        if rule not in ("all", "freq", "extend", "floor4", "exact2"):
            raise ValueError(rule)

    def limit(self, chain):
        if self.rule == "all":
            return len(chain)
        n = 0
        for i, key in enumerate(chain):
            if self.counter is not None:
                self.counter[key] += 1
                count = self.counter[key]
            else:
                count = self.sketch.observe(key)
            if i == n and count >= 2:
                n += 1
        if self.rule == "extend" and n >= 2:
            return len(chain)
        if self.rule == "floor4":
            return max(n, min(4, len(chain)))
        return n


class Bloom:
    """Monotone superset of submitted stores. Reset only with an empty namespace."""
    def __init__(self, bits=21, hashes=6):
        assert 3 <= bits and bits*hashes <= 128
        self.data = bytearray(1 << (bits-3))
        self.bits, self.mask, self.hashes = bits, (1 << bits)-1, hashes

    def add(self, key):
        for _ in range(self.hashes):
            i = key & self.mask
            self.data[i >> 3] |= 1 << (i & 7)
            key >>= self.bits

    def __contains__(self, key):
        for _ in range(self.hashes):
            i = key & self.mask
            if not self.data[i >> 3] & (1 << (i & 7)):
                return False
            key >>= self.bits
        return True
