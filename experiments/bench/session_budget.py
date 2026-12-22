"""Session admission by prefix length. The backend remains the only source of KV hits."""
from dataclasses import dataclass

MIB=1024**2
BLOCK=512
KV_BLOCK=72*MIB  # Qwen3-4B BF16, including K and V for all 36 layers.


@dataclass(frozen=True)
class Budget:
    host_bytes:int=10*1024*MIB
    block_bytes:int=KV_BLOCK
    block_tokens:int=BLOCK
    numerator:int=3
    denominator:int=4

    def __post_init__(self):
        if min(self.host_bytes,self.block_bytes,self.block_tokens,self.numerator)<=0:
            raise ValueError("positive shape and capacity required")
        if self.numerator>self.denominator:
            raise ValueError("headroom out of range")

    def tokens(self,slots):
        if slots is None or slots<=0:
            return None
        blocks=self.host_bytes*self.numerator//(self.denominator*self.block_bytes*slots)
        return blocks*self.block_tokens if blocks else None

    def params(self,slots):
        """Use only in a pool with known concurrency and KV layout."""
        n=self.tokens(slots)
        if n is None:
            return {}
        return {"lmcache.max_offload_tokens":n}

    def pressure_params(self,slots,local_blocks,min_blocks,shared_blocks):
        """Conservative opt-in for a homogeneous multi-turn pool.

        Configuration bounds, not statistics from future requests. All lengths are
        in whole offload blocks. At most shared_blocks of the first min_blocks
        can be common to any two sessions. Unknown metadata keeps native writes.
        """
        if any(type(x) is not int for x in (slots,local_blocks,min_blocks,shared_blocks)):
            return {}
        if slots<2 or local_blocks<=0 or not 0<=shared_blocks<min_blocks:
            return {}
        minimum=shared_blocks+slots*(min_blocks-shared_blocks)
        if minimum<=max(local_blocks,self.host_bytes//self.block_bytes):
            return {}
        n=self.tokens(slots)
        if not n or n<=shared_blocks*self.block_tokens:
            return {}
        return self.params(slots)
