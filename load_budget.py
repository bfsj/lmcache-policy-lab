"""Online estimate for a full-chunk L1 store. No oracle batch width or suffix."""
def reserve(prompt, computed, accepted, chunk):
    """Charge one decode token or the prompt work still visible to the scheduler."""
    if accepted is None and not computed:
        # Pending lookup: optimistic lower bound on the unmatched tail.
        return max(1, prompt % chunk)
    return max(1, prompt - max(computed, accepted or 0))


def retrieve(hit, work, budget, chunk):
    # Only consider trading off a single chunk. Keep longer hits.
    return bool(hit and (hit != chunk or work + hit > budget))
