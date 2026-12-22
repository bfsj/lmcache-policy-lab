"""Fixed experiment assignments and per-step protection at the native vLLM boundary."""
from hashlib import sha256

CAP = 512
BASE = 1024
ARMS = ("default", "quota", "protect", "both")
# Williams square: every directed adjacent pair occurs once per window.
DESIGN = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def runs(names, rounds):
    if (names, rounds) != ("AB", 8):
        raise ValueError("Requires A/B, four rounds per step treatment")
    for i, order in enumerate(DESIGN, start=1):
        for window in names:
            for key in order if window == "A" else order[::-1]:
                # Preserve the request generator and the two unchanged LMCache arms.
                yield window, i + 4 * (key // 2), ("default", "quota")[key % 2]


def treatment(rep, arm):
    if not 1 <= rep <= 8 or arm not in ("default", "quota"):
        raise ValueError((rep, arm))
    return ARMS[2 * (rep > 4) + (arm == "quota")]


def assignments():
    result = {sha256(b"unmeasured/warm").hexdigest(): ("warm", False)}
    for window, rep, arm in runs("AB", 8):
        label = f"{window}-{rep}-{arm}"
        result[sha256(("slots-v1/" + label).encode()).hexdigest()] = (label, rep > 4)
    return result


def decide(active, n_decode, n_running, n_waiting):
    # n_decode is sampled before native scheduling, after the previous submission.
    # No future reuse, exact output lengths, token content or observed timings.
    return CAP if active and n_decode > 0 and n_running + n_waiting > n_decode else 0


def call_native(engine, limit, schedule, throttle):
    if not limit:
        return schedule(throttle)
    cfg = engine.scheduler_config
    old, adaptive = cfg.long_prefill_token_threshold, engine.adaptive_long_prefill_threshold
    try:
        cfg.long_prefill_token_threshold = limit
        engine.adaptive_long_prefill_threshold = False
        return schedule(throttle)
    finally:
        cfg.long_prefill_token_threshold = old
        engine.adaptive_long_prefill_threshold = adaptive
